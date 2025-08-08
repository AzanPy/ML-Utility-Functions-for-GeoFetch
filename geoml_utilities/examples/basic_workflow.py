#!/usr/bin/env python3
'''
Basic workflow example for GeoML utilities
'''

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from geoml_utilities import GeoMLPipeline, create_sample_data

def main():
    print("GeoML Utilities - Basic Workflow Example")
    print("=" * 50)
    
    # Initialize the pipeline
    pipeline = GeoMLPipeline()
    
    # Create sample data
    print("\n1. Creating sample expression data...")
    sample_data = create_sample_data('expression', n_samples=200, n_features=50)
    print(f"Sample data shape: {sample_data.shape}")
    
    # Prepare data for ML
    print("\n2. Preparing data for ML pipeline...")
    processed_data = pipeline.prepare_data(
        sample_data, 
        data_type='expression',
        target_column='condition',
        normalize=True
    )
    
    print(f"Training data shape: {processed_data['train']['X'].shape}")
    print(f"Validation data shape: {processed_data['validation']['X'].shape}")
    print(f"Test data shape: {processed_data['test']['X'].shape}")
    
    # List available models
    print("\n3. Listing available models...")
    try:
        models = pipeline.list_available_models('rna')
        print(f"Available models: {models}")
    except Exception as e:
        print(f"Could not list models: {e}")
    
    # Train a simple model (using sklearn as fallback)
    print("\n4. Training model...")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    
    # Create a simple model for demonstration
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(processed_data['train']['X'], processed_data['train']['y'])
    
    # Make predictions
    print("\n5. Making predictions...")
    predictions = pipeline.predict(model, processed_data['test'])
    
    # Calculate accuracy
    if len(predictions.shape) > 1 and predictions.shape[1] > 1:
        pred_classes = np.argmax(predictions, axis=1)
    else:
        pred_classes = (predictions > 0.5).astype(int).flatten()
    
    accuracy = accuracy_score(processed_data['test']['y'], pred_classes)
    print(f"Test accuracy: {accuracy:.4f}")
    
    # Demonstrate interpretation
    print("\n6. Feature interpretation...")
    interpretation = pipeline.interpret(model, processed_data['test'], method='gradient')
    
    feature_importance = interpretation.get('feature_importance', [])
    if len(feature_importance) > 0:
        top_features = np.argsort(feature_importance)[-5:]
        print("Top 5 most important features:")
        for i, idx in enumerate(reversed(top_features)):
            print(f"  {i+1}. Feature {idx}: {feature_importance[idx]:.4f}")
    
    print("\n" + "=" * 50)
    print("Basic workflow completed successfully!")

if __name__ == "__main__":
    main()
