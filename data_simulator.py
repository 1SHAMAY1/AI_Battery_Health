import pandas as pd
import numpy as np
import os

def generate_battery_data(num_cycles=200):
    all_data = []
    initial_capacity = 2.0
    
    print(f"--- Simulating {num_cycles} Battery Life Cycles ---")
    
    for cycle in range(1, num_cycles + 1):
        # Degrade capacity over time
        capacity = initial_capacity * (0.998 ** cycle) + np.random.normal(0, 0.005)
        
        for time_step in range(1, 51): 
            voltage = 4.2 - (time_step * 0.02) - (cycle * 0.001) + np.random.normal(0, 0.01)
            temp = 25 + (time_step * 0.2) + (cycle * 0.01) + np.random.normal(0, 0.1)
            current = 1.0 + np.random.normal(0, 0.02)
            
            all_data.append({
                'cycle': cycle,
                'time_step': time_step,
                'voltage': voltage,
                'current': current,
                'temperature': temp,
                'capacity': capacity
            })
            
    return pd.DataFrame(all_data)

os.makedirs('data', exist_ok=True)
battery_df = generate_battery_data()
battery_df.to_csv('data/battery_signals.csv', index=False)

print("\nSuccess! Simulated battery data saved to 'data/battery_signals.csv'")
