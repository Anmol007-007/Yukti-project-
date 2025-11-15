"""
Model Training Script
Trains a Random Forest classifier for plant health prediction
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import load_and_preprocess

class PlantHealthModel:
    """Plant Health Prediction Model"""
    
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        self.preprocessor = None
        self.feature_names = ['temperature', 'soil_moisture', 'ph', 'humidity', 'light_intensity']
    
    def train(self, X_train, y_train):
        """Train the model"""
        print("\nTraining Random Forest model...")
        self.model.fit(X_train, y_train)
        print("Training completed!")
    
    def evaluate(self, X_test, y_test, class_names):
        """Evaluate model performance"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        return accuracy, y_pred, cm
    
    def get_feature_importance(self):
        """Get feature importance scores"""
        importance = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("\nFeature Importance:")
        print(feature_importance)
        return feature_importance
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.model.predict_proba(X)
    
    def save(self, model_path, preprocessor_path):
        """Save model and preprocessor"""
        joblib.dump(self.model, model_path)
        joblib.dump(self.preprocessor, preprocessor_path)
        print(f"\nModel saved to: {model_path}")
        print(f"Preprocessor saved to: {preprocessor_path}")
    
    @staticmethod
    def load(model_path, preprocessor_path):
        """Load trained model and preprocessor"""
        model_obj = PlantHealthModel()
        model_obj.model = joblib.load(model_path)
        model_obj.preprocessor = joblib.load(preprocessor_path)
        print(f"Model loaded from: {model_path}")
        return model_obj

def plot_confusion_matrix(cm, class_names, save_path=None):
    """Plot confusion matrix heatmap"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Confusion matrix saved to: {save_path}")
    else:
        plt.show()
    plt.close()

def plot_feature_importance(feature_importance, save_path=None):
    """Plot feature importance"""
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'], feature_importance['importance'])
    plt.xlabel('Importance')
    plt.title('Feature Importance for Plant Health Prediction')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Feature importance plot saved to: {save_path}")
    else:
        plt.show()
    plt.close()

def main():
    """Main training pipeline"""
    print("="*50)
    print("PLANT HEALTH PREDICTION - MODEL TRAINING")
    print("="*50)
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    train_path = base_dir / 'data' / 'raw' / 'train_data.csv'
    test_path = base_dir / 'data' / 'raw' / 'test_data.csv'
    model_dir = base_dir / 'models'
    model_dir.mkdir(exist_ok=True)
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    X_train, y_train, X_test, y_test, preprocessor = load_and_preprocess(
        train_path, test_path
    )
    
    # Create and train model
    model = PlantHealthModel()
    model.preprocessor = preprocessor
    model.train(X_train, y_train)
    
    # Evaluate model
    class_names = preprocessor.get_class_names()
    accuracy, y_pred, cm = model.evaluate(X_test, y_test, class_names)
    
    # Feature importance
    feature_importance = model.get_feature_importance()
    
    # Save model and preprocessor
    model_path = model_dir / 'plant_health_model.pkl'
    preprocessor_path = model_dir / 'preprocessor.pkl'
    model.save(model_path, preprocessor_path)
    
    # Save plots
    plot_dir = base_dir / 'models'
    plot_confusion_matrix(cm, class_names, save_path=plot_dir / 'confusion_matrix.png')
    plot_feature_importance(feature_importance, save_path=plot_dir / 'feature_importance.png')
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)
    print(f"\nFinal Test Accuracy: {accuracy*100:.2f}%")
    print("\nYou can now use the model for predictions!")
    print("- CLI: python src/predict_cli.py")
    print("- Web: python src/app.py")

if __name__ == '__main__':
    main()
