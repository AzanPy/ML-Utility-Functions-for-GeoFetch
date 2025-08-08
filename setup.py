from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="geoml-utilities",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Machine Learning utilities for genomics data analysis with Kipoi integration",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/geoml-utilities",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
    ],
    extras_require={
        "kipoi": ["kipoi>=0.6.0", "kipoi_interpret>=0.1.0"],
        "dl": ["tensorflow>=2.6.0", "torch>=1.9.0"],
        "viz": ["matplotlib>=3.3.0", "seaborn>=0.11.0"],
        "dev": ["pytest>=6.0", "pytest-cov>=2.0", "black>=21.0", "flake8>=3.9"],
    },
    entry_points={
        "console_scripts": [
            "geoml=geoml_utilities.core:main",
        ],
    },
    include_package_data=True,
)
