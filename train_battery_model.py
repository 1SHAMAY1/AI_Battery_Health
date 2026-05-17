import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

print("--- Loading Signal Data ---")
df = pd.read_csv('data/battery_signals.csv')

print("--- Extracting Signal Features ---")
# Aggregate raw sensor signals into statistical features per cycle
features = df.groupby('cycle').agg({
    'voltage': ['mean', 'min', 'std'],
    'temperature': ['mean', 'max'],
    'current': ['mean'],
    'capacity': 'first'
}).reset_index()

features.columns = ['cycle', 'voltage_mean', 'voltage_min', 'voltage_std', 
                    'temperature_mean', 'temperature_max', 'current_mean', 'capacity']

X = features.drop(['cycle', 'capacity'], axis=1)
y = features['capacity']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("--- Training Battery RUL Model ---")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance Metrics:")
print(f"Mean Absolute Error: {mae:.4f} Ah")
print(f"R2 Score: {r2*100:.2f}%")

os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/battery_model.pkl')
joblib.dump(list(X.columns), 'models/feature_names.pkl')

print("\nBattery health model exported successfully.")
