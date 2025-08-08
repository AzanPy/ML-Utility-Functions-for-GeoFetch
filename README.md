# GeoML Utilities

Machine Learning utilities for genomics data analysis with Kipoi model zoo integration.

## Features

- **Unified ML Pipeline**: Single interface for training, prediction, and interpretation
- **Kipoi Integration**: Seamless access to 2000+ pre-trained genomics models
- **Multiple Interpretation Methods**: Gradient-based, LIME, SHAP, and ISM methods
- **Flexible Data Handling**: Support for expression, sequence, and variant data
- **Production Ready**: Comprehensive error handling and logging

## Installation

```bash
pip install -e .

# For full Kipoi support
pip install -e ".[kipoi]"

# For deep learning backends
pip install -e ".[dl]"

# For visualization
pip install -e ".[viz]"

# For development
pip install -e ".[dev]"
