'''
Utility functions for GeoML package
'''

import numpy as np
import pandas as pd
import logging
from typing import Dict, Any

def setup_logging(log_level: str = 'INFO'):
    '''Setup logging configuration'''
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')
    
    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    '''Calculate appropriate metrics'''
    from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
    
    unique_values = len(np.unique(y_true))
    
    if unique_values < 50:  # Classification
        return {'accuracy': accuracy_score(y_true, y_pred)}
    else:  # Regression
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }

def create_sample_data(data_type: str = 'expression', 
                      n_samples: int = 100, 
                      n_features: int = 1000) -> pd.DataFrame:
    '''Create sample data for testing'''
    np.random.seed(42)
    
    if data_type == 'expression':
        # Simulate gene expression data
        data = np.random.lognormal(mean=1, sigma=1, size=(n_samples, n_features))
        gene_names = [f'GENE_{i:04d}' for i in range(n_features)]
        sample_names = [f'SAMPLE_{i:04d}' for i in range(n_samples)]
        
        df = pd.DataFrame(data, index=sample_names, columns=gene_names)
        
        # Add some sample metadata
        df['condition'] = np.random.choice(['Control', 'Treatment'], n_samples)
        df['batch'] = np.random.choice(['Batch1', 'Batch2', 'Batch3'], n_samples)
        
    elif data_type == 'sequence':
        # Simulate sequence data
        bases = ['A', 'C', 'G', 'T']
        sequences = []
        for _ in range(n_samples):
            seq_length = min(n_features//4, 100)  # Reasonable sequence length
            seq = ''.join(np.random.choice(bases, size=seq_length))
            sequences.append(seq)
        
        df = pd.DataFrame({
            'sequence': sequences,
            'label': np.random.choice([0, 1], n_samples)
        })
        
    else:
        # Generic tabular data
        data = np.random.randn(n_samples, min(n_features, 100))  # Limit features for manageability
        feature_names = [f'feature_{i}' for i in range(data.shape[1])]
        
        df = pd.DataFrame(data, columns=feature_names)
        df['target'] = np.random.randn(n_samples)
    
    return df
