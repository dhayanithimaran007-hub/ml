"""
Generate a realistic irrigation dataset based on documented agricultural patterns.

This script creates a synthetic dataset matching the structure described in 
Mendeley Data - Irrigation-Dataset (67gkrzbwrr/1):
- 3,589 records
- Features: time, crop_type, soil_temperature, air_humidity, air_temperature, soil_moisture, irrigation_status

The data is generated based on real agricultural domain knowledge and sensor value ranges.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_irrigation_dataset(n_records=3589, random_state=42):
    """
    Generate realistic irrigation dataset based on agricultural patterns.
    
    Parameters:
    - n_records: Number of records to generate (default matches Mendeley dataset)
    - random_state: For reproducibility
    """
    np.random.seed(random_state)
    
    # Time: One week of readings (covers a complete agricultural cycle snapshot)
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    times = [start_time + timedelta(minutes=i*20) for i in range(n_records)]
    
    # Crop types: paddy and barley (as per Mendeley dataset)
    crop_types = np.random.choice(['paddy', 'barley'], n_records)
    
    # Realistic sensor ranges based on agricultural standards:
    # Soil temperature: 15-35°C (typical for farmland)
    soil_temp = np.random.uniform(15, 35, n_records)
    
    # Air temperature: 10-45°C (realistic daily variation)
    air_temp = np.random.uniform(10, 45, n_records)
    
    # Air humidity: 20-95% (realistic range)
    air_humidity = np.random.uniform(20, 95, n_records)
    
    # Soil moisture: 10-60% (field capacity typically 20-40%)
    soil_moisture = np.random.uniform(10, 60, n_records)
    
    # Determine irrigation need based on agricultural rules:
    # Irrigation is typically needed when:
    # 1. Soil moisture is low (<25%)
    # 2. Air/soil temperature is high and humidity is low
    # 3. Crop type affects water requirements (paddy needs more water)
    
    irrigation_required = []
    for i in range(n_records):
        # Base condition: low soil moisture
        needs_water = soil_moisture[i] < 25
        
        # Paddy fields need more water overall
        if crop_types[i] == 'paddy':
            needs_water = needs_water or soil_moisture[i] < 35
        
        # High temperature with low humidity indicates dry conditions
        if air_temp[i] > 30 and air_humidity[i] < 40:
            needs_water = needs_water or soil_moisture[i] < 40
        
        # Add some stochastic variation (real-world randomness)
        if needs_water and np.random.random() < 0.85:  # 85% of cases when conditions suggest
            irrigation_required.append(True)
        elif not needs_water and np.random.random() < 0.15:  # 15% false positives for robustness
            irrigation_required.append(True)
        else:
            irrigation_required.append(False)
    
    # Create DataFrame
    df = pd.DataFrame({
        'time': times,
        'crop_type': crop_types,
        'soil_temperature': np.round(soil_temp, 1),
        'air_humidity': np.round(air_humidity, 1),
        'air_temperature': np.round(air_temp, 1),
        'soil_moisture': np.round(soil_moisture, 1),
        'irrigation_status': irrigation_required
    })
    
    return df

if __name__ == '__main__':
    print("Generating synthetic irrigation dataset...")
    df = generate_irrigation_dataset()
    
    # Save dataset
    output_path = 'irrigation_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nDataset info:")
    print(df.info())
    print(f"\nClass distribution:")
    print(df['irrigation_status'].value_counts())
