#!/usr/bin/env python3
'''
Model interpretation demonstration
'''

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from geoml_utilities import GeoMLPipeline, create_sample_data
from sklearn.ensemble import RandomForestRegressor

def main():
    print("GeoML Utilities - Interpretation Demo")
    print("=" * 50)
    
    # Initialize pipeline
    pipeline = GeoMLPipeline()
    
    # Create sample data
    print("\n1. Creating sample data...")
    data = create_sample_data('expression', n_samples=150, n_features=20)
    
    # Create a continuous target for regression
    data['expression_score'] = (data.iloc[:, :5].mean(axis=1) + 
                               np.random.normal(0, 0.1, len(data)))
    
    print(f"Data shape: {data.shape}")
    
    # Prepare data
    print("\n2. Preparing data...")
    processed_data = pipeline.prepare_data(
        data,
        data_type='expression',
        target_column='expression_score'
    )
    
    # Train a model
    print("\n3. Training regression model...")
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(processed_data['train']['X'], processed_data['train']['y'])
    
    # Make predictions
    predictions = model.predict(processed_data['test']['X'])
    mse = np.mean((processed_data['test']['y'] - predictions) ** 2)
    print(f"Test MSE: {mse:.4f}")
    
    # Model interpretation
    print("\n4. Model interpretation...")
    
    # Prepare interpretation data
    interp_data = {
        'X': processed_data['test']['X'][:10],  # First 10 test samples
        'y': processed_data['test']['y'][:10]
    }
    
    # Try different interpretation methods
    methods = ['gradient', 'lime']
    
    for method in methods:
        print(f"\n  Testing {method} interpretation...")
        try:
            interpretation = pipeline.interpret(
                model,
                interp_data,
                method=method
            )
            
            feature_importance = interpretation.get('feature_importance', [])
            if len(feature_importance) > 0:
                print(f"    ✓ {method}: Feature importance calculated ({len(feature_importance)} features)")
                
                # Show top 5 features
                top_indices = np.argsort(np.abs(feature_importance))[-5:]
                print(f"    Top 5 important features:")
                for i, idx in enumerate(reversed(top_indices)):
                    print(f"      {i+1}. Feature {idx}: {feature_importance[idx]:.4f}")
            else:
                print(f"    ⚠ {method}: No feature importance calculated")
                
        except Exception as e:
            print(f"    ✗ {method} failed: {str(e)[:50]}...")
    
    print("\n" + "=" * 50)
    print("Interpretation demo completed!")
    print(f"Model performance: MSE = {mse:.4f}")

if __name__ == "__main__":
    main()
