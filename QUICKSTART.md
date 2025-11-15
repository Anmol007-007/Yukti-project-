# Quick Start Guide

## Step 1: Install Dependencies

```powershell
pip install -r requirements.txt
```

## Step 2: Generate Synthetic Data

```powershell
python src/generate_data.py
```

This creates training and test datasets in `data/raw/`.

## Step 3: Train the Model

```powershell
python src/train_model.py
```

This will:
- Load and preprocess the data
- Train a Random Forest model
- Evaluate performance
- Save the model to `models/`
- Generate visualizations

## Step 4: Test the Model

### Option A: Command Line Interface (CLI)

```powershell
python src/predict_cli.py
```

Enter sensor values when prompted. The CLI will:
- Show prediction results
- Display confidence levels
- Provide recommendations

### Option B: Web Interface

```powershell
python src/app.py
```

Then open your browser and go to: **http://localhost:5000**

The web interface provides:
- User-friendly form for sensor inputs
- Visual confidence indicators
- Color-coded health status
- Actionable recommendations

## Using Your Own Dataset

When you have real sensor data:

1. Format your CSV with these columns:
   - `temperature`
   - `soil_moisture`
   - `ph`
   - `humidity`
   - `light_intensity`
   - `health_status` (Healthy, Stressed, or Critical)

2. Replace files in `data/raw/`:
   - `train_data.csv` - Your training data
   - `test_data.csv` - Your test data (optional)

3. Retrain the model:
   ```powershell
   python src/train_model.py
   ```

## Troubleshooting

**Model not found error:**
- Make sure you've run `python src/train_model.py` first

**Import errors:**
- Verify all dependencies are installed: `pip install -r requirements.txt`

**Port already in use (web interface):**
- Edit `src/app.py` and change the port number in the last line
