'''
Model Training Module - Handles fine-tuning and transfer learning
'''

import numpy as np
import logging
from typing import Dict, Any
from sklearn.model_selection import train_test_split

class ModelTrainer:
    '''Handles training and fine-tuning of Kipoi models'''
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def train(self, 
             base_model: Any,
             train_data: Dict[str, Any],
             validation_data: Dict[str, Any] = None,
             epochs: int = 10,
             batch_size: int = 32,
             learning_rate: float = 0.001,
             **kwargs) -> Any:
        '''Train/fine-tune a model'''
        try:
            self.logger.info("Starting model training...")
            
            # Extract data
            X_train = train_data['X']
            y_train = train_data['y']
            
            if validation_data is not None:
                X_val = validation_data['X']
                y_val = validation_data['y']
            else:
                # Split training data for validation
                X_train, X_val, y_train, y_val = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42
                )
            
            # Get the underlying model
            if hasattr(base_model, 'model'):
                raw_model = base_model.model
            else:
                raw_model = base_model
            
            # Simple training for sklearn-like models
            if hasattr(raw_model, 'fit'):
                raw_model.fit(X_train, y_train)
                
                # Evaluate on validation set if possible
                if hasattr(raw_model, 'score'):
                    val_score = raw_model.score(X_val, y_val)
                    self.logger.info(f"Validation score: {val_score:.4f}")
            
            self.logger.info("Model training completed successfully")
            return raw_model
            
        except Exception as e:
            self.logger.error(f"Error during model training: {e}")
            raise
