'''
Main GeoML Pipeline - Unified interface for all ML operations
'''
import os
import logging
from typing import Dict, Any, Optional, List, Union
import pandas as pd
import numpy as np

from .model_manager import KipoiModelManager
from .training import ModelTrainer
from .prediction import ModelPredictor
from .interpretation import ModelInterpreter
from .data_interface import DataProcessor

class GeoMLPipeline:
    '''
    Main pipeline class that orchestrates all ML operations
    
    Usage:
        pipeline = GeoMLPipeline()
        model = pipeline.train_model('Xpresso/human_median', data)
        predictions = pipeline.predict(model, test_data)
        interpretation = pipeline.interpret(model, test_data)
    '''
    
    def __init__(self, cache_dir: str = None):
        '''Initialize the GeoML pipeline'''
        self.cache_dir = cache_dir or os.path.expanduser("~/.geoml_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Initialize components
        self.model_manager = KipoiModelManager(cache_dir=self.cache_dir)
        self.data_processor = DataProcessor()
        self.trainer = ModelTrainer()
        self.predictor = ModelPredictor()
        self.interpreter = ModelInterpreter()
        
        # Storage for trained models
        self.trained_models = {}
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def list_available_models(self, task: str = None) -> List[str]:
        '''List available Kipoi models'''
        return self.model_manager.list_models(task_filter=task)
    
    def load_model(self, model_name: str) -> Any:
        '''Load a pre-trained model from Kipoi'''
        return self.model_manager.load_model(model_name)
    
    def prepare_data(self, 
                    data: Union[pd.DataFrame, np.ndarray, str],
                    data_type: str = 'expression',
                    **kwargs) -> Dict[str, Any]:
        '''Prepare data for ML pipeline'''
        return self.data_processor.prepare_data(data, data_type, **kwargs)
    
    def train_model(self, 
                   X_train=None,
                   y_train=None,
                   model_type: str = 'random_forest',
                   model_name: str = None,
                   train_data: Dict[str, Any] = None,
                   validation_data: Dict[str, Any] = None,
                   **training_kwargs) -> str:
        '''Train/fine-tune a model with flexible input formats'''
        
        # Handle flexible input formats
        if train_data is None and X_train is not None and y_train is not None:
            train_data = {'X': X_train, 'y': y_train}
        elif train_data is None:
            raise ValueError("Must provide either train_data dict or X_train, y_train separately")
        
        # Use model_type if model_name not provided
        if model_name is None:
            model_name = model_type
        
        try:
            # Load the base model
            base_model = self.model_manager.load_model(model_name)
            
            # Train the model
            trained_model = self.trainer.train(
                base_model, 
                train_data, 
                validation_data,
                **training_kwargs
            )
            
            # Store trained model
            model_id = f"{model_name.replace('/', '_')}_{len(self.trained_models)}"
            self.trained_models[model_id] = trained_model
            
            self.logger.info(f"Model trained and stored with ID: {model_id}")
            return model_id
            
        except Exception as e:
            self.logger.error(f"Error training model {model_name}: {e}")
            raise
    
    def predict(self, 
               model: Union[str, Any],
               data: Union[Dict[str, Any], np.ndarray],
               batch_size: int = 32) -> np.ndarray:
        '''Make predictions using a trained model'''
        # Get model object
        if isinstance(model, str):
            if model in self.trained_models:
                model_obj = self.trained_models[model]
            else:
                model_obj = self.model_manager.load_model(model)
        else:
            model_obj = model
        
        # Handle different data formats
        if isinstance(data, np.ndarray):
            data = {'X': data}
        
        return self.predictor.predict(model_obj, data, batch_size)
    
    def interpret(self,
                 model: Union[str, Any],
                 data: Dict[str, Any],
                 method: str = 'gradient',
                 **kwargs) -> Dict[str, Any]:
        '''Interpret model predictions'''
        # Get model object
        if isinstance(model, str):
            if model in self.trained_models:
                model_obj = self.trained_models[model]
            else:
                model_obj = self.model_manager.load_model(model)
        else:
            model_obj = model
        
        return self.interpreter.interpret(model_obj, data, method, **kwargs)
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        '''Get information about a Kipoi model'''
        return self.model_manager.get_model_info(model_name)
    
    def evaluate_model(self, 
                      model: Union[str, Any],
                      X_test=None,
                      y_test=None,
                      test_data: Dict[str, Any] = None) -> Dict[str, float]:
        '''Evaluate model performance on test data with flexible input formats'''
        
        # Handle flexible input formats
        if test_data is None and X_test is not None and y_test is not None:
            test_data = {'X': X_test, 'y': y_test}
        elif test_data is None:
            raise ValueError("Must provide either test_data dict or X_test, y_test separately")
        
        try:
            predictions = self.predict(model, test_data)
            y_true = test_data['y']
            
            # Import metrics
            from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, f1_score
            
            # Determine task type
            unique_values = len(np.unique(y_true))
            
            if unique_values < 50:  # Classification
                if len(predictions.shape) > 1 and predictions.shape[1] > 1:
                    y_pred = np.argmax(predictions, axis=1)
                else:
                    y_pred = (predictions > 0.5).astype(int).flatten()
                
                return {
                    'accuracy': accuracy_score(y_true, y_pred),
                    'f1': f1_score(y_true, y_pred, average='weighted'),
                    'task_type': 'classification'
                }
            else:  # Regression
                if len(predictions.shape) > 1:
                    predictions = predictions.flatten()
                
                return {
                    'mse': mean_squared_error(y_true, predictions),
                    'rmse': np.sqrt(mean_squared_error(y_true, predictions)),
                    'r2': r2_score(y_true, predictions),
                    'f1': r2_score(y_true, predictions),  # Use R² as F1 equivalent for regression
                    'task_type': 'regression'
                }
                
        except Exception as e:
            self.logger.error(f"Error evaluating model: {e}")
            raise
