import logging
from typing import List, Dict, Any

class KipoiModelManager:
    '''Manager for Kipoi models - handles discovery, loading, and caching'''

    def __init__(self, cache_dir: str = None):
        self.cache_dir = cache_dir
        self.logger = logging.getLogger(__name__)
        self.model_cache = {}

    def list_models(self, task_filter: str = None) -> List[str]:
        '''List available Kipoi models'''
        try:
            import kipoi
            all_models = kipoi.list_models()

            if task_filter is None:
                return all_models[:10]  # Return first 10 for demo

            # Filter by task type
            filtered = [m for m in all_models if task_filter.lower() in m.lower()]
            return filtered[:10]

        except ImportError:
            self.logger.warning("Kipoi not available")
            return ['Xpresso/human_median', 'AttentiveChrome/E003']
        except Exception as e:
            self.logger.error(f"Error listing models: {e}")
            return []

    def load_model(self, model_name: str):
        '''Load a Kipoi model'''
        try:
            import kipoi
            self.logger.info(f"Loading Kipoi model: {model_name}")
            model = kipoi.get_model(model_name)
            return model

        except ImportError:
            self.logger.warning("Kipoi not installed; returning mock model")
            return MockKipoiModel(model_name)

        except Exception as e:
            self.logger.error(f"Error loading Kipoi model {model_name}: {e}")
            # Handle ensemble fallback specially
            if model_name.lower().startswith('ensemble'):
                return MockEnsembleModel(model_name)
            return MockKipoiModel(model_name)

    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        '''Get detailed information about a model'''
        try:
            import kipoi
            return kipoi.get_model_descr(model_name)
        except Exception:
            return {
                'model': model_name,
                'info': {'doc': f'Mock model info for {model_name}'}
            }


class MockKipoiModel:
    '''Mock Kipoi model for testing when Kipoi is not available'''

    def __init__(self, name):
        self.name = name
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(n_estimators=10, random_state=42)

    def predict(self, X):
        '''Mock prediction with probability output'''
        if not hasattr(self.model, 'classes_'):
            # Fit with dummy data if not fitted
            import numpy as np
            dummy_X = np.random.random((10, X.shape[1]))
            dummy_y = np.random.randint(0, 2, 10)
            self.model.fit(dummy_X, dummy_y)

        return self.model.predict_proba(X)


class MockEnsembleModel:
    '''Mock ensemble model for testing ensemble workflows'''

    def __init__(self, name):
        self.name = name
        from sklearn.ensemble import VotingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression

        # Simple ensemble of RF and logistic regression
        self.model = VotingClassifier([
            ('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
            ('lr', LogisticRegression(solver='liblinear', random_state=42))
        ])

    def predict(self, X):
        '''Mock ensemble prediction with probability output'''
        if not hasattr(self.model, 'classes_'):
            # Fit with dummy data if not fitted
            import numpy as np
            dummy_X = np.random.random((10, X.shape[1]))
            dummy_y = np.random.randint(0, 2, 10)
            self.model.fit(dummy_X, dummy_y)

        return self.model.predict_proba(X)
