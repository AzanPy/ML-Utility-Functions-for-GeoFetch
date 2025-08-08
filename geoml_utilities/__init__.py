'''
GeoML Utilities - Machine Learning utilities for genomics data analysis
Integrates with Kipoi model zoo for training, prediction, and interpretation
'''

__version__ = "0.1.0"
__author__ = "Your Name"

from .core import GeoMLPipeline
from .model_manager import KipoiModelManager
from .training import ModelTrainer
from .prediction import ModelPredictor
from .interpretation import ModelInterpreter
from .data_interface import DataProcessor
from .utils import create_sample_data, setup_logging, calculate_metrics

__all__ = [
    'GeoMLPipeline',
    'KipoiModelManager', 
    'ModelTrainer',
    'ModelPredictor',
    'ModelInterpreter',
    'DataProcessor',
    'create_sample_data',
    'setup_logging',
    'calculate_metrics'
]
