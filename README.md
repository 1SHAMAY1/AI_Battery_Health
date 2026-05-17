# AI Battery Health Monitor (Signal Processing & ML)

This project implements an end-to-end pipeline for predicting the Remaining Useful Life (RUL) of Lithium-Ion batteries. It uses signal processing techniques to extract health indicators from raw sensor data (Voltage, Temperature, and Current).

## Project Overview
Predicting battery degradation is a critical challenge in Electric Vehicles (EVs) and consumer electronics. This application demonstrates:
- **Signal Analysis**: Processing time-series sensor data into meaningful health features.
- **Machine Learning**: Training a Random Forest Regressor to predict battery capacity fade.
- **Interactive Dashboard**: A Streamlit interface for real-time battery state-of-health (SoH) monitoring.

## Technical Implementation
- **Data Source**: Simulated signals based on the NASA Prognostics Center of Excellence Battery Dataset.
- **Feature Engineering**: Extraction of statistical indicators (Mean, Variance, Min/Max) from discharge cycles.
- **Performance**: High-accuracy prediction of capacity degradation over 200+ cycles.

## Tech Stack
- Python
- Scikit-Learn
- Pandas & NumPy
- Plotly (Interactive Visualization)
- Streamlit

## Installation and Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/1SHAMAY1/AI_Battery_Health.git
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the complete pipeline (Setup, Train, and Launch):
   ```bash
   run_app.bat
   ```

## License
This project is licensed under the MIT License - see the LICENSE file for details.
