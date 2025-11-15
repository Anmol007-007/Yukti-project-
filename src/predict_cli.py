"""
CLI Prediction Interface
Test the plant health model from the command line
"""

import numpy as np
import pandas as pd
from pathlib import Path
from train_model import PlantHealthModel

def print_banner():
    """Print welcome banner"""
    print("\n" + "="*60)
    print("        PLANT HEALTH PREDICTION SYSTEM - CLI")
    print("="*60)

def print_sensor_ranges():
    """Print expected sensor ranges"""
    print("\nSensor Value Ranges:")
    print("-" * 40)
    print("  Temperature:      0-50°C (optimal: 20-28°C)")
    print("  Soil Moisture:    0-100% (optimal: 40-70%)")
    print("  pH Level:         0-14 (optimal: 6.0-7.0)")
    print("  Humidity:         0-100% (optimal: 50-75%)")
    print("  Light Intensity:  0-2000 lux (optimal: 300-800 lux)")
    print("-" * 40)

def get_sensor_input():
    """Get sensor values from user"""
    print("\nEnter sensor readings:")
    
    try:
        temperature = float(input("  Temperature (°C): "))
        soil_moisture = float(input("  Soil Moisture (%): "))
        ph = float(input("  pH Level: "))
        humidity = float(input("  Humidity (%): "))
        light_intensity = float(input("  Light Intensity (lux): "))
        
        return {
            'temperature': temperature,
            'soil_moisture': soil_moisture,
            'ph': ph,
            'humidity': humidity,
            'light_intensity': light_intensity
        }
    except ValueError:
        print("\nError: Please enter valid numeric values!")
        return None

def predict_health(model, sensor_data):
    """Make prediction using the model"""
    # Create DataFrame
    df = pd.DataFrame([sensor_data])
    
    # Preprocess
    X, _ = model.preprocessor.prepare_features(df, fit=False)
    
    # Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    # Decode prediction
    health_status = model.preprocessor.decode_prediction(prediction)
    
    return health_status, probabilities

def print_prediction(health_status, probabilities, class_names):
    """Print prediction results"""
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    print(f"\nPlant Health Status: {health_status}")
    print(f"\nConfidence Levels:")
    for class_name, prob in zip(class_names, probabilities):
        bar_length = int(prob * 40)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        print(f"  {class_name:12s} [{bar}] {prob*100:.1f}%")
    
    # Recommendations
    print("\n" + "-"*60)
    if health_status == "Healthy":
        print("✓ Your plant is in good health!")
        print("  Continue current care routine.")
    elif health_status == "Stressed":
        print("⚠ Your plant is experiencing stress.")
        print("  Check sensor readings and adjust conditions.")
    else:  # Critical
        print("✗ CRITICAL: Your plant needs immediate attention!")
        print("  Review all environmental factors urgently.")
    print("-"*60)

def main():
    """Main CLI loop"""
    print_banner()
    
    # Load model
    base_dir = Path(__file__).parent.parent
    model_path = base_dir / 'models' / 'plant_health_model.pkl'
    preprocessor_path = base_dir / 'models' / 'preprocessor.pkl'
    
    if not model_path.exists() or not preprocessor_path.exists():
        print("\n❌ Error: Model not found!")
        print("Please train the model first by running:")
        print("  python src/train_model.py")
        return
    
    print("\nLoading model...")
    model = PlantHealthModel.load(model_path, preprocessor_path)
    class_names = model.preprocessor.get_class_names()
    print("✓ Model loaded successfully!")
    
    # Main loop
    while True:
        print_sensor_ranges()
        
        # Get input
        sensor_data = get_sensor_input()
        if sensor_data is None:
            continue
        
        # Make prediction
        health_status, probabilities = predict_health(model, sensor_data)
        
        # Display results
        print_prediction(health_status, probabilities, class_names)
        
        # Continue?
        print("\n")
        choice = input("Predict another? (y/n): ").lower()
        if choice != 'y':
            print("\nThank you for using Plant Health Prediction System!")
            print("="*60 + "\n")
            break

if __name__ == '__main__':
    main()
