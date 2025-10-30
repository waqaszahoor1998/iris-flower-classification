"""
Dataset Module
Handles loading, saving, and exploring the Iris dataset.
Supports both sklearn built-in dataset and Kaggle dataset.
"""

import os
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris


class IrisDataset:
    """Class to handle Iris dataset operations."""
    
    def __init__(self, use_kaggle=False, kaggle_file=None):
        """
        Initialize the dataset.
        
        Args:
            use_kaggle (bool): If True, load from Kaggle CSV file
            kaggle_file (str): Path to Kaggle CSV file
        """
        self.use_kaggle = use_kaggle
        self.kaggle_file = kaggle_file
        self.iris = None
        self.df = None
        
        if not use_kaggle:
            # Load from sklearn
            self.iris = load_iris()
        else:
            # Load from Kaggle CSV
            self.iris = self.load_from_kaggle(kaggle_file)
    
    def load_from_kaggle(self, filepath):
        """
        Load dataset from Kaggle CSV file.
        
        Args:
            filepath (str): Path to CSV file
            
        Returns:
            sklearn-like Bunch object
        """
        import types
        
        # Load CSV
        df = pd.read_csv(filepath)
        
        # Extract features (all columns except species)
        feature_cols = [col for col in df.columns if col != 'species']
        data = df[feature_cols].values
        
        # Extract target (species)
        species_to_num = {'Setosa': 0, 'Versicolor': 1, 'Virginica': 2,
                          'setosa': 0, 'versicolor': 1, 'virginica': 2,
                          'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
        
        target = np.array([species_to_num.get(s, 0) for s in df['species'].values])
        
        # Create sklearn-like object
        iris_bunch = types.SimpleNamespace()
        iris_bunch.data = data
        iris_bunch.target = target
        iris_bunch.feature_names = feature_cols
        iris_bunch.target_names = ['setosa', 'versicolor', 'virginica']
        
        return iris_bunch
        
    def load_and_save(self, filename='iris_dataset.csv'):
        """
        Load the Iris dataset and save it as CSV.
        
        Args:
            filename (str): Name of the CSV file to save
            
        Returns:
            tuple: (iris dataset object, pandas DataFrame)
        """
        print("=" * 60)
        print("DATASET LOADING AND SAVING")
        print("=" * 60)
        
        if self.use_kaggle:
            # Load from saved Kaggle CSV
            if self.kaggle_file and os.path.exists(self.kaggle_file):
                self.df = pd.read_csv(self.kaggle_file)
                print(f"\n[+] Loaded Kaggle dataset from {self.kaggle_file}")
            else:
                print("\n[ERROR] Kaggle file not found. Loading from sklearn instead.")
                self.iris = load_iris()
                self._create_dataframe_from_sklearn(filename)
        else:
            # Create DataFrame from sklearn dataset
            self._create_dataframe_from_sklearn(filename)
        
        print(f"[+] Dataset contains {self.df.shape[0]} samples with {self.df.shape[1]-2} features")
        
        return self.iris, self.df
    
    def _create_dataframe_from_sklearn(self, filename):
        """Create DataFrame from sklearn dataset and save to CSV."""
        self.df = pd.DataFrame(data=self.iris.data, columns=self.iris.feature_names)
        self.df['target'] = self.iris.target
        self.df['species'] = self.df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        # Save to CSV
        self.df.to_csv(filename, index=False)
        print(f"\n[+] Dataset saved as '{filename}'")
    
    def explore(self):
        """
        Display dataset exploration information.
        
        Returns:
            pandas DataFrame: The loaded dataset
        """
        print("\n" + "=" * 60)
        print("DATASET EXPLORATION")
        print("=" * 60)
        
        if self.df is None:
            # Load if not already loaded
            self.iris, self.df = self.load_and_save()
        
        print("\nDataset Shape:", self.df.shape)
        print("\nFirst 10 rows:")
        print(self.df.head(10))
        print("\nDataset Info:")
        print(self.df.info())
        print("\nBasic Statistics:")
        print(self.df.describe())
        print("\nClass Distribution:")
        print(self.df['species'].value_counts())
        
        return self.df
    
    def get_data(self):
        """
        Get the loaded dataset.
        
        Returns:
            tuple: (iris object, DataFrame)
        """
        if self.df is None:
            self.iris, self.df = self.load_and_save()
        
        return self.iris, self.df

