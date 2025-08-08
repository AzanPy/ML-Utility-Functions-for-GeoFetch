'''
Model Interpretation Module - Feature importance and model explanation
'''

import numpy as np
import logging
from typing import Dict, Any

class ModelInterpreter:
    '''Handles model interpretation using various methods'''
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def interpret(self,
                 model: Any,
                 data: Dict[str, Any],
                 method: str = 'gradient',
                 **kwargs) -> Dict[str, Any]:
        '''Interpret model predictions using specified method'''
        try:
            self.logger.info(f"Starting model interpretation using {method} method...")
            
            if method == 'gradient':
                results = self._gradient_interpretation(model, data, **kwargs)
            elif method in ['lime', 'shap', 'deeplift', 'ism']:
                results = self._fallback_interpretation(model, data, method)
            else:
                results = self._fallback_interpretation(model, data, method)
            
            self.logger.info("Model interpretation completed")
            return results
            
        except Exception as e:
            self.logger.error(f"Error during interpretation: {e}")
            raise
    
    def _gradient_interpretation(self, model, data, **kwargs):
        '''Gradient-based interpretation'''
        try:
            # Try using kipoi_interpret if available
            import kipoi_interpret
            from kipoi_interpret.importance_scores.gradient import GradientXInput
            
            interpreter = GradientXInput(model)
            X = data['X'] if isinstance(data, dict) else data
            importance_scores = interpreter.score(X)
            
            return {
                'method': 'gradient',
                'importance_scores': importance_scores,
                'feature_importance': np.mean(np.abs(importance_scores), axis=0)
            }
            
        except ImportError:
            self.logger.warning("kipoi_interpret not available, using fallback method")
            return self._fallback_interpretation(model, data, 'gradient')
    
    def _fallback_interpretation(self, model, data, method):
        '''Fallback interpretation using permutation importance'''
        try:
            from sklearn.inspection import permutation_importance
            from sklearn.metrics import accuracy_score
            
            X = data['X'] if isinstance(data, dict) else data
            
            # Generate dummy targets by predicting on the data
            if hasattr(model, 'predict'):
                y_pred = model.predict(X)
            else:
                y_pred = np.random.randint(0, 2, len(X))
            
            # Define scoring function
            def model_score(X_test, y_test):
                try:
                    pred = model.predict(X_test)
                    if len(pred.shape) > 1 and pred.shape[1] > 1:
                        pred = np.argmax(pred, axis=1)
                    return accuracy_score(y_test, pred)
                except:
                    return 0.5  # Random baseline
            
            # Calculate permutation importance
            result = permutation_importance(
                model_score, X, y_pred, n_repeats=5, random_state=42, scoring=None
            )
            
            return {
                'method': f'{method}_fallback',
                'feature_importance': result.importances_mean,
                'importance_std': result.importances_std
            }
            
        except Exception as e:
            self.logger.warning(f"Fallback interpretation failed: {e}")
            # Return zero importance as last resort
            X = data['X'] if isinstance(data, dict) else data
            return {
                'method': f'{method}_zero',
                'feature_importance': np.zeros(X.shape[1] if len(X.shape) > 1 else 10),
                'importance_std': np.zeros(X.shape[1] if len(X.shape) > 1 else 10)
            }
