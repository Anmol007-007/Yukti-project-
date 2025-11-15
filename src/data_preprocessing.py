"""
Data Preprocessing Module
Functions for loading and preparing plant health data
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pathlib import Path

class PlantDataPreprocessor:
    """Handles data loading, cleaning, and preprocessing"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = ['temperature', 'soil_moisture', 'ph', 'humidity', 'light_intensity']
        self.target_column = 'health_status'
    
    def load_data(self, filepath):
        """Load data from CSV file"""
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} samples from {filepath}")
        return df
    
    def clean_data(self, df):
        """Clean and validate data"""
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values
        df = df.dropna()
        
        # Validate sensor ranges
        df = df[
            (df['temperature'] >= 0) & (df['temperature'] <= 50) &
            (df['soil_moisture'] >= 0) & (df['soil_moisture'] <= 100) &
            (df['ph'] >= 0) & (df['ph'] <= 14) &
            (df['humidity'] >= 0) & (df['humidity'] <= 100) &
            (df['light_intensity'] >= 0) & (df['light_intensity'] <= 2000)
        ]
        
        print(f"After cleaning: {len(df)} samples")
        return df
    
    def prepare_features(self, df, fit=False):
        """
        Prepare features for training/prediction
        
        Args:
            df: DataFrame with sensor data
            fit: Whether to fit the scaler (True for training, False for prediction)
        
        Returns:
            X: Scaled feature matrix
            y: Encoded target labels (if present)
        """
        X = df[self.feature_columns].values
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        y = None
        if self.target_column in df.columns:
            if fit:
                y = self.label_encoder.fit_transform(df[self.target_column])
            else:
                y = self.label_encoder.transform(df[self.target_column])
        
        return X_scaled, y
    
    def get_class_names(self):
        """Return the class names in order"""
        return self.label_encoder.classes_
    
    def decode_prediction(self, encoded_label):
        """Convert encoded label back to class name"""
        return self.label_encoder.inverse_transform([encoded_label])[0]

def load_and_preprocess(train_path, test_path=None):
    """
    Load and preprocess training and test data
    
    Returns:
        X_train, y_train, X_test, y_test, preprocessor
    """
    preprocessor = PlantDataPreprocessor()
    
    # Load and prepare training data
    train_df = preprocessor.load_data(train_path)
    train_df = preprocessor.clean_data(train_df)
    X_train, y_train = preprocessor.prepare_features(train_df, fit=True)
    
    print(f"\nTraining set shape: {X_train.shape}")
    print(f"Class distribution:")
    for class_name, count in zip(*np.unique(y_train, return_counts=True)):
        label = preprocessor.decode_prediction(class_name)
        print(f"  {label}: {count}")
    
    # Load and prepare test data if provided
    X_test, y_test = None, None
    if test_path:
        test_df = preprocessor.load_data(test_path)
        test_df = preprocessor.clean_data(test_df)
        X_test, y_test = preprocessor.prepare_features(test_df, fit=False)
        print(f"Test set shape: {X_test.shape}")
    
    return X_train, y_train, X_test, y_test, preprocessor
