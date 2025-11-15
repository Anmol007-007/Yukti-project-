"""
Flask Web Application
Web interface for plant health prediction
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from pathlib import Path
from train_model import PlantHealthModel

app = Flask(__name__, 
            template_folder='../templates',
            static_folder='../static')

# Global model variable
model = None
class_names = None

def load_model():
    """Load the trained model"""
    global model, class_names
    
    base_dir = Path(__file__).parent.parent
    model_path = base_dir / 'models' / 'plant_health_model.pkl'
    preprocessor_path = base_dir / 'models' / 'preprocessor.pkl'
    
    if not model_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError("Model files not found. Please train the model first.")
    
    model = PlantHealthModel.load(model_path, preprocessor_path)
    class_names = model.preprocessor.get_class_names()
    print("Model loaded successfully!")

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get data from request
        data = request.json
        
        # Create DataFrame
        sensor_data = {
            'temperature': float(data['temperature']),
            'soil_moisture': float(data['soil_moisture']),
            'ph': float(data['ph']),
            'humidity': float(data['humidity']),
            'light_intensity': float(data['light_intensity'])
        }
        
        df = pd.DataFrame([sensor_data])
        
        # Preprocess
        X, _ = model.preprocessor.prepare_features(df, fit=False)
        
        # Predict
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        
        # Decode prediction
        health_status = model.preprocessor.decode_prediction(prediction)
        
        # Create response
        response = {
            'health_status': health_status,
            'probabilities': {
                class_name: float(prob) 
                for class_name, prob in zip(class_names, probabilities)
            },
            'recommendation': get_recommendation(health_status)
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

def get_recommendation(health_status):
    """Get recommendation based on health status"""
    recommendations = {
        'Healthy': 'Your plant is in excellent health! Continue with your current care routine.',
        'Stressed': 'Your plant is experiencing some stress. Review the sensor readings and adjust environmental conditions as needed.',
        'Critical': 'CRITICAL: Your plant requires immediate attention! Check all environmental factors urgently and take corrective action.'
    }
    return recommendations.get(health_status, 'Unknown status')

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("="*60)
    print("        PLANT HEALTH PREDICTION SYSTEM - WEB")
    print("="*60)
    print("\nStarting web server...")
    
    try:
        load_model()
        print("\nServer ready!")
        print("Access the application at: http://localhost:5000")
        print("Press Ctrl+C to stop the server")
        print("="*60 + "\n")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please run: python src/train_model.py")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
