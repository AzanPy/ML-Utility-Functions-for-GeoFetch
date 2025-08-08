'''
Model Prediction Module - Handle batch predictions and inference
'''

import numpy as np
import logging
from typing import Dict, Any

class ModelPredictor:
    '''Handles predictions using trained models'''
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def predict(self, 
               model: Any,
               data: Dict[str, Any],
               batch_size: int = 32) -> np.ndarray:
        '''Make predictions using a trained model'''
        try:
            self.logger.info("Making predictions...")
            
            X = data['X'] if isinstance(data, dict) else data
            
            # Make predictions
            if hasattr(model, 'predict'):
                predictions = model.predict(X)
            elif hasattr(model, 'predict_proba'):
                predictions = model.predict_proba(X)
            else:
                # For callable models
                predictions = model(X)
                if hasattr(predictions, 'numpy'):
                    predictions = predictions.numpy()
            
            self.logger.info(f"Predictions completed. Shape: {predictions.shape if hasattr(predictions, 'shape') else 'N/A'}")
            return predictions
            
        except Exception as e:
            self.logger.error(f"Error during prediction: {e}")
            raise
