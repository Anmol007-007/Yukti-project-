# Plant Health Prediction System

An ML-based system that predicts plant health status based on sensor data from IoT devices.

## Features
- Sensor data processing (temperature, soil moisture, pH, humidity, light)
- Random Forest classification model
- CLI interface for testing
- Web interface for easy interaction
- Synthetic data generator for training

## Project Structure
```
plant-health-prediction/
├── data/
│   ├── raw/              # Raw sensor data
│   └── processed/        # Processed datasets
├── notebooks/            # Jupyter notebooks for exploration
├── src/                  # Source code
│   ├── generate_data.py  # Synthetic data generator
│   ├── data_preprocessing.py
│   ├── train_model.py    # Model training
│   ├── predict_cli.py    # CLI testing interface
│   └── app.py            # Web interface
├── models/               # Saved models
├── static/               # Web assets
└── templates/            # HTML templates
```

## Installation

```powershell
pip install -r requirements.txt
```

## Usage

### 1. Generate Synthetic Data (optional)
```powershell
python src/generate_data.py
```

### 2. Train the Model
```powershell
python src/train_model.py
```

### 3. Test the Model

#### CLI Interface
```powershell
python src/predict_cli.py
```

#### Web Interface
```powershell
python src/app.py
```
Then open http://localhost:5000 in your browser.

## Sensor Parameters

- **Temperature**: 15-40°C
- **Soil Moisture**: 20-80%
- **pH Level**: 5.5-7.5
- **Humidity**: 40-90%
- **Light Intensity**: 100-1000 lux

## Health Categories

- **Healthy**: Optimal conditions
- **Stressed**: Suboptimal conditions
- **Critical**: Requires immediate attention
