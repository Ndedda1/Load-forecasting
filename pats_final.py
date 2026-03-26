import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# --- 1. PAGE CONFIG & THEME ---
st.set_page_config(page_title="Clinic Load Forecaster", layout="wide", page_icon="🏥")

# Professional Clinical Styling
st.markdown("""
    <style>
    [data-testid="stMetricValue"] { font-size: 32px; font-weight: 700; color: #0047AB; }
    .stAlert { border-radius: 10px; border-left: 5px solid #0047AB; }
    .main { background-color: #fdfdfd; }
    </style>
    """, unsafe_allow_html=True)

st.title("🏥 Clinical Patient Load Intelligence")
st.caption("Advanced Forecasting Pipeline | Powered by Double Exponential Smoothing")

# --- 2. SIDEBAR: DATA INPUT & EXPORT ---
st.sidebar.header("📥 Data Management")
uploaded_file = st.sidebar.file_uploader("Upload Daily Diagnosis Log", type=['xlsx', 'csv'])

# --- 3. THE ENGINE ---
if uploaded_file:
    try:
        # Load Data
        if uploaded_file.name.endswith('.xlsx'):
            df_raw = pd.read_excel(uploaded_file)
        else:
            df_raw = pd.read_csv(uploaded_file)
            
        visit_cols = [c for c in df_raw.columns if 'visits' in c.lower()]
        
        if 'disease_name' not in df_raw.columns:
            st.error("Missing 'disease_name' column in the uploaded file.")
            st.stop()

        all_predictions = {}
        historical_avgs = {}

        # Run Forecast for every row
        for index, row in df_raw.iterrows():
            disease = row['disease_name']
            history = row[visit_cols].values.flatten().astype(float)
            
            # ETS Modeling
            try:
                model = ExponentialSmoothing(history, trend='add', seasonal=None).fit()
                forecast = max(0, round(model.forecast(1)[0]))
            except:
                # Robust Fallback (Last 3 days weighted)
                forecast = round((history[-1]*0.5) + (history[-2]*0.3) + (history[-3]*0.2)) if len(history) >= 3 else round(history[-1])
            
            all_predictions[disease] = forecast
            historical_avgs[disease] = np.mean(history)

        # --- 4. EXECUTIVE KPI LAYER ---
        total_predicted = sum(all_predictions.values())
        max_disease = max(all_predictions, key=all_predictions.get)
        
        # Calculate Insight for the Highest Load Disease
        curr_pred = all_predictions[max_disease]
        hist_avg = historical_avgs[max_disease]
        pct_diff = ((curr_pred - hist_avg) / hist_avg * 100) if hist_avg > 0 else 0
        trend_label = "Surge Warning" if pct_diff > 20 else "Typical Load"

        st.subheader("📊 Executive Summary")
        kpi1, kpi2, kpi3 = st.columns([1, 2, 1])
        
        with kpi1:
            st.metric("Total Clinic Forecast", f"{total_predicted} Patients")
        
        with kpi2:
            st.info(f"**Primary Staffing Priority:** `{max_disease}`\n\n"
                    f"Expecting **{curr_pred}** cases. This is a **{trend_label}** "
                    f"({abs(int(pct_diff))}% vs. month average).")

        with kpi3:
            status_icon = "🔴" if total_predicted > 55 else "🟢"
            st.metric("Clinic Capacity", f"{status_icon} {'Critical' if total_predicted > 55 else 'Stable'}")

        # --- 5. TOP 10 BAR CHART (THE OVERVIEW) ---
        st.markdown("---")
        st.subheader("📈 Staffing Priority: Top 10 Predicted Loads")
        
        # Prepare Plotting Data
        forecast_df = pd.DataFrame(list(all_predictions.items()), columns=['Disease', 'Forecast'])
        top_10_df = forecast_df.sort_values(by='Forecast', ascending=False).head(10)
        
        fig_bar = px.bar(
            top_10_df, x='Forecast', y='Disease', 
            orientation='h', color='Forecast',
            color_continuous_scale='Blues',
            text='Forecast',
            labels={'Forecast': 'Expected Patients', 'Disease': ''}
        )
        fig_bar.update_layout(yaxis={'categoryorder':'total ascending'}, height=450, margin=dict(t=20))
        st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': True})

        # --- 6. SINGLE-SELECT DEEP DIVE (THE WHY) ---
        st.markdown("---")
        st.subheader("🔍 Historical Deep Dive")
        
        selected_disease = st.selectbox(
            "Select a disease to investigate specific trends and model logic:",
            options=top_10_df['Disease'].tolist(),
            index=0
        )

        if selected_disease:
            row_data = df_raw[df_raw['disease_name'] == selected_disease]
            hist_vals = row_data[visit_cols].values.flatten().astype(float)
            pred_val = all_predictions[selected_disease]
            
            fig_line = go.Figure()
            # Historical Data
            fig_line.add_trace(go.Scatter(
                x=list(range(len(hist_vals))), y=hist_vals, 
                name='Actual History', line=dict(color='#0047AB', width=3), mode='lines+markers'
            ))
            # Forecast Point
            fig_line.add_trace(go.Scatter(
                x=[len(hist_vals)], y=[pred_val], 
                name='Forecast Tomorrow', marker=dict(color='red', size=15, symbol='star')
            ))
            
            # Confidence Shading (MAE 17.26)
            fig_line.add_trace(go.Scatter(
                x=[len(hist_vals), len(hist_vals)],
                y=[pred_val - 17.26, pred_val + 17.26],
                mode='lines', name='Error Margin',
                line=dict(color='rgba(255, 0, 0, 0.15)', width=25)
            ))

            fig_line.update_layout(title=f"Detailed History: {selected_disease}", 
                                  hovermode="x unified", height=400)
            st.plotly_chart(fig_line, use_container_width=True)
            st.caption("💡 Tip: Click the camera icon on the top right of any chart to save it as an image.")

        # --- 7. EXPORT & FULL DATA TABLE ---
        st.markdown("---")
        st.subheader("📂 Full Forecast Data")
        st.dataframe(forecast_df.sort_values(by='Forecast', ascending=False), use_container_width=True)

        # Download Button in Sidebar
        csv = forecast_df.to_csv(index=False).encode('utf-8')
        st.sidebar.markdown("---")
        st.sidebar.download_button(
            label="Download Full CSV Report",
            data=csv,
            file_name='clinic_forecast_results.csv',
            mime='text/csv'
        )

    except Exception as e:
        st.error(f"Processing Error: {e}")
        st.info("Please verify your column names match the expected 'visits_X_Month' format.")

else:
    # Landing State
    st.image("https://img.icons8.com/clouds/200/hospital.png")
    st.info("Welcome. Please upload your daily patient log via the sidebar to generate the intelligence dashboard.")