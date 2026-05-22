from setuptools import setup, find_packages

setup(
    name="machine-learning",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
    ],
    python_requires=">=3.8",
)
