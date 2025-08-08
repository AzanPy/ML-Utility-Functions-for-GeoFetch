'''
Data Interface Module - Handle data preprocessing and formatting
'''

import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Union
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class DataProcessor:
    '''Handles data preprocessing and formatting for ML pipelines'''
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.scalers = {}
        self.encoders = {}
    
    def prepare_data(self, 
                    data: Union[pd.DataFrame, np.ndarray, str],
                    data_type: str = 'expression',
                    target_column: str = None,
                    test_size: float = 0.2,
                    validation_size: float = 0.1,
                    normalize: bool = True,
                    **kwargs) -> Dict[str, Any]:
        '''Prepare data for ML pipeline'''
        try:
            self.logger.info(f"Preparing {data_type} data for ML pipeline...")
            
            # Load data
            df = self._load_data(data)
            
            # Process based on data type
            if data_type == 'expression':
                processed_data = self._process_expression_data(df, **kwargs)
            elif data_type == 'sequence':
                processed_data = self._process_sequence_data(df, **kwargs)
            else:
                processed_data = self._process_generic_data(df, **kwargs)
            
            # Extract features and targets
            if target_column and target_column in processed_data.columns:
                X = processed_data.drop(columns=[target_column])
                y = processed_data[target_column]
                supervised = True
                
                # Encode target if it's categorical
                if y.dtype == 'object':
                    encoder = LabelEncoder()
                    y = encoder.fit_transform(y)
                    self.encoders['target'] = encoder
                    
            else:
                X = processed_data.select_dtypes(include=[np.number])
                y = None
                supervised = False
                self.logger.info("No target column specified, preparing for unsupervised learning")
            
            # Normalize features if requested
            if normalize and len(X.select_dtypes(include=[np.number]).columns) > 0:
                X = self._normalize_features(X)
            
            # Split data
            if supervised:
                splits = self._split_supervised_data(X, y, test_size, validation_size)
            else:
                splits = self._split_unsupervised_data(X, test_size, validation_size)
            
            self.logger.info("Data preparation completed successfully")
            return splits
            
        except Exception as e:
            self.logger.error(f"Error preparing data: {e}")
            raise
    
    def _load_data(self, data) -> pd.DataFrame:
        '''Load data from various sources'''
        if isinstance(data, pd.DataFrame):
            return data
        elif isinstance(data, np.ndarray):
            return pd.DataFrame(data)
        elif isinstance(data, str):
            if data.endswith('.csv'):
                return pd.read_csv(data)
            elif data.endswith('.xlsx'):
                return pd.read_excel(data)
            elif data.endswith('.tsv'):
                return pd.read_csv(data, sep='\t')
            else:
                raise ValueError(f"Unsupported file format: {data}")
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")
    
    def _process_expression_data(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        '''Process gene expression data'''
        processed = df.copy()
        
        # Log transformation if requested
        if kwargs.get('log_transform', True):
            numeric_cols = processed.select_dtypes(include=[np.number]).columns
            processed[numeric_cols] = np.log2(processed[numeric_cols] + 1)
        
        return processed
    
    def _process_sequence_data(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        '''Process sequence data'''
        # For now, return as is - sequence encoding would be more complex
        return df
    
    def _process_generic_data(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        '''Process generic tabular data'''
        processed = df.copy()
        
        # Handle missing values
        numeric_cols = processed.select_dtypes(include=[np.number]).columns
        processed[numeric_cols] = processed[numeric_cols].fillna(processed[numeric_cols].mean())
        
        return processed
    
    def _normalize_features(self, X: pd.DataFrame) -> pd.DataFrame:
        '''Normalize features'''
        scaler = StandardScaler()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            X_normalized = X.copy()
            X_normalized[numeric_cols] = scaler.fit_transform(X[numeric_cols])
            self.scalers['feature_scaler'] = scaler
            return X_normalized
        else:
            return X
    
    def _split_supervised_data(self, X: pd.DataFrame, y: pd.Series, 
                              test_size: float, validation_size: float) -> Dict[str, Any]:
        '''Split data for supervised learning'''
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Second split: train vs validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42
        )
        
        return {
            'train': {'X': X_train.values, 'y': y_train.values if hasattr(y_train, 'values') else y_train},
            'validation': {'X': X_val.values, 'y': y_val.values if hasattr(y_val, 'values') else y_val},
            'test': {'X': X_test.values, 'y': y_test.values if hasattr(y_test, 'values') else y_test},
            'feature_names': list(X.columns),
            'supervised': True
        }
    
    def _split_unsupervised_data(self, X: pd.DataFrame, 
                               test_size: float, validation_size: float) -> Dict[str, Any]:
        '''Split data for unsupervised learning'''
        # First split: train+val vs test
        X_temp, X_test = train_test_split(X, test_size=test_size, random_state=42)
        
        # Second split: train vs validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val = train_test_split(X_temp, test_size=val_size_adjusted, random_state=42)
        
        return {
            'train': {'X': X_train.values},
            'validation': {'X': X_val.values},
            'test': {'X': X_test.values},
            'feature_names': list(X.columns),
            'supervised': False
        }
