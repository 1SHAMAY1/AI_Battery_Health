import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px

st.set_page_config(page_title="AI Battery Health Monitor", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'battery_model.pkl')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'battery_signals.csv')

st.title("AI Hardware Health Monitor")
st.write("Predicting Remaining Useful Life (RUL) using Signal Processing.")

if not os.path.exists(MODEL_PATH) or not os.path.exists(DATA_PATH):
    st.error("Model or Data missing! Run simulator and trainer first.")
else:
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    
    st.sidebar.header("Sensor Controls")
    max_cycles = int(df['cycle'].max())
    selected_cycle = st.sidebar.slider("Select Battery Cycle", 1, max_cycles, 100)
    
    cycle_data = df[df['cycle'] == selected_cycle]
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Live Signal Analysis")
        features = {
            'voltage_mean': cycle_data['voltage'].mean(),
            'voltage_min': cycle_data['voltage'].min(),
            'voltage_std': cycle_data['voltage'].std(),
            'temperature_mean': cycle_data['temperature'].mean(),
            'temperature_max': cycle_data['temperature'].max(),
            'current_mean': cycle_data['current'].mean()
        }
        
        input_df = pd.DataFrame([features])
        prediction = model.predict(input_df)[0]
        actual = cycle_data['capacity'].iloc[0]
        
        st.metric("Predicted Capacity", f"{prediction:.4f} Ah", delta=f"{prediction-2.0:.4f} Ah")
        st.metric("Actual Capacity", f"{actual:.4f} Ah")
        
        health_percent = (prediction / 2.0) * 100
        st.progress(health_percent / 100)
        st.write(f"State of Health (SoH): {health_percent:.2f}%")

    with col2:
        st.subheader("Voltage and Temperature Signals")
        fig = px.line(cycle_data, x='time_step', y=['voltage', 'temperature'], 
                     title=f"Sensor Readings for Cycle {selected_cycle}",
                     labels={'value': 'Reading', 'time_step': 'Discharge Time'},
                     color_discrete_sequence=['#10b981', '#ef4444'])
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    
    st.subheader("Battery Degradation Trend")
    lifetime_df = df.groupby('cycle')['capacity'].first().reset_index()
    fig_trend = px.area(lifetime_df, x='cycle', y='capacity', 
                       title="Capacity Fade over 200 Cycles",
                       labels={'capacity': 'Capacity (Ah)', 'cycle': 'Cycle Number'},
                       color_discrete_sequence=['#3b82f6'])
    st.plotly_chart(fig_trend, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.info("This project uses 1D-Signal Processing to monitor hardware degradation.")
