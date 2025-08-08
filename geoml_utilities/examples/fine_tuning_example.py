#!/usr/bin/env python3
'''
Fine-tuning example with Kipoi models
'''

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geoml_utilities import GeoMLPipeline, create_sample_data

def main():
    print("GeoML Utilities - Fine-tuning Example")
    print("=" * 50)
    
    # Initialize pipeline
    pipeline = GeoMLPipeline()
    
    # Create sample data
    print("\n1. Creating sample data...")
    data = create_sample_data('expression', n_samples=100, n_features=30)
    print(f"Data shape: {data.shape}")
    
    # Prepare data
    print("\n2. Preparing data...")
    processed_data = pipeline.prepare_data(
        data,
        data_type='expression',
        target_column='condition'
    )
    
    # Try to use Kipoi model or fallback
    print("\n3. Training model...")
    try:
        # Try Kipoi model
        model_name = "Xpresso/human_median"
        model_info = pipeline.get_model_info(model_name)
        print(f"Using Kipoi model: {model_name}")
        
        trained_model_id = pipeline.train_model(
            model_name,
            processed_data['train'],
            processed_data['validation'],
            epochs=3
        )
        
        print(f"Model fine-tuned with ID: {trained_model_id}")
        
        # Make predictions
        predictions = pipeline.predict(trained_model_id, processed_data['test'])
        print(f"Predictions completed")
        
    except Exception as e:
        print(f"Kipoi model training failed: {e}")
        print("Using fallback approach...")
        
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(processed_data['train']['X'], processed_data['train']['y'])
        
        predictions = pipeline.predict(model, processed_data['test'])
        print("Fallback model training completed")
    
    print("\n" + "=" * 50)
    print("Fine-tuning example completed!")

if __name__ == "__main__":
    main()
