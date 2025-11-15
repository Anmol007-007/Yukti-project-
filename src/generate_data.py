"""
Synthetic Plant Health Dataset Generator
Generates realistic sensor data with corresponding health labels
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Define optimal ranges for plant health
OPTIMAL_RANGES = {
    'temperature': (20, 28),      # Celsius
    'soil_moisture': (40, 70),    # Percentage
    'ph': (6.0, 7.0),             # pH scale
    'humidity': (50, 75),         # Percentage
    'light_intensity': (300, 800) # Lux
}

def generate_healthy_sample():
    """Generate sensor readings for a healthy plant"""
    return {
        'temperature': np.random.uniform(*OPTIMAL_RANGES['temperature']),
        'soil_moisture': np.random.uniform(*OPTIMAL_RANGES['soil_moisture']),
        'ph': np.random.uniform(*OPTIMAL_RANGES['ph']),
        'humidity': np.random.uniform(*OPTIMAL_RANGES['humidity']),
        'light_intensity': np.random.uniform(*OPTIMAL_RANGES['light_intensity']),
        'health_status': 'Healthy'
    }

def generate_stressed_sample():
    """Generate sensor readings for a stressed plant"""
    stress_type = np.random.choice(['temperature', 'moisture', 'ph', 'light', 'humidity'])
    
    sample = generate_healthy_sample()
    
    if stress_type == 'temperature':
        sample['temperature'] = np.random.choice([
            np.random.uniform(15, 19),   # Too cold
            np.random.uniform(29, 35)    # Too hot
        ])
    elif stress_type == 'moisture':
        sample['soil_moisture'] = np.random.choice([
            np.random.uniform(25, 39),   # Too dry
            np.random.uniform(71, 85)    # Too wet
        ])
    elif stress_type == 'ph':
        sample['ph'] = np.random.choice([
            np.random.uniform(5.5, 5.9), # Too acidic
            np.random.uniform(7.1, 7.5)  # Too alkaline
        ])
    elif stress_type == 'humidity':
        sample['humidity'] = np.random.choice([
            np.random.uniform(30, 49),   # Too dry
            np.random.uniform(76, 85)    # Too humid
        ])
    else:  # light
        sample['light_intensity'] = np.random.choice([
            np.random.uniform(100, 299),  # Too dark
            np.random.uniform(801, 1000)  # Too bright
        ])
    
    sample['health_status'] = 'Stressed'
    return sample

def generate_critical_sample():
    """Generate sensor readings for a critical plant"""
    sample = generate_healthy_sample()
    
    # Multiple factors out of range
    num_issues = np.random.randint(2, 4)
    issues = np.random.choice(['temperature', 'moisture', 'ph', 'humidity', 'light'], 
                              size=num_issues, replace=False)
    
    for issue in issues:
        if issue == 'temperature':
            sample['temperature'] = np.random.choice([
                np.random.uniform(10, 14),   # Very cold
                np.random.uniform(36, 42)    # Very hot
            ])
        elif issue == 'moisture':
            sample['soil_moisture'] = np.random.choice([
                np.random.uniform(15, 24),   # Very dry
                np.random.uniform(86, 95)    # Waterlogged
            ])
        elif issue == 'ph':
            sample['ph'] = np.random.choice([
                np.random.uniform(4.5, 5.4), # Very acidic
                np.random.uniform(7.6, 8.5)  # Very alkaline
            ])
        elif issue == 'humidity':
            sample['humidity'] = np.random.choice([
                np.random.uniform(20, 29),   # Very dry
                np.random.uniform(86, 95)    # Very humid
            ])
        else:  # light
            sample['light_intensity'] = np.random.choice([
                np.random.uniform(50, 99),    # Very dark
                np.random.uniform(1001, 1200) # Very bright
            ])
    
    sample['health_status'] = 'Critical'
    return sample

def generate_dataset(n_samples=1000, healthy_ratio=0.5, stressed_ratio=0.35, critical_ratio=0.15):
    """
    Generate a balanced dataset of plant health samples
    
    Args:
        n_samples: Total number of samples
        healthy_ratio: Proportion of healthy samples
        stressed_ratio: Proportion of stressed samples
        critical_ratio: Proportion of critical samples
    
    Returns:
        DataFrame with sensor readings and health labels
    """
    n_healthy = int(n_samples * healthy_ratio)
    n_stressed = int(n_samples * stressed_ratio)
    n_critical = n_samples - n_healthy - n_stressed
    
    data = []
    
    # Generate healthy samples
    for _ in range(n_healthy):
        data.append(generate_healthy_sample())
    
    # Generate stressed samples
    for _ in range(n_stressed):
        data.append(generate_stressed_sample())
    
    # Generate critical samples
    for _ in range(n_critical):
        data.append(generate_critical_sample())
    
    # Create DataFrame and shuffle
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)
    
    return df

def main():
    """Generate and save the dataset"""
    print("Generating synthetic plant health dataset...")
    
    # Generate training data
    train_data = generate_dataset(n_samples=1000)
    
    # Generate test data
    test_data = generate_dataset(n_samples=200)
    
    # Create output directory if it doesn't exist
    output_dir = Path(__file__).parent.parent / 'data' / 'raw'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save datasets
    train_path = output_dir / 'train_data.csv'
    test_path = output_dir / 'test_data.csv'
    
    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
    
    print(f"\nDataset generated successfully!")
    print(f"Training data: {train_path} ({len(train_data)} samples)")
    print(f"Test data: {test_path} ({len(test_data)} samples)")
    print(f"\nClass distribution (training):")
    print(train_data['health_status'].value_counts())
    print(f"\nSample data:")
    print(train_data.head())

if __name__ == '__main__':
    main()
