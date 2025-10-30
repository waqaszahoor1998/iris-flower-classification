"""
Preprocessing Module
Handles data preprocessing and feature scaling.
"""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:
    """Class to handle data preprocessing operations."""
    
    def __init__(self, test_size=0.2, random_state=42):
        """
        Initialize the preprocessor.
        
        Args:
            test_size (float): Proportion of data to use for testing
            random_state (int): Random seed for reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
    
    def split_and_scale(self, iris):
        """
        Split dataset into train/test and scale features.
        
        Args:
            iris: sklearn Iris dataset object
            
        Returns:
            tuple: (X_train_scaled, X_test_scaled, y_train, y_test, scaler)
        """
        print("\n" + "=" * 60)
        print("DATA PREPROCESSING")
        print("=" * 60)
        
        # Split features and target
        X = iris.data
        y = iris.target
        
        # Split into training and testing sets (with stratification for balanced split)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state, 
            stratify=y  # Ensures balanced class distribution in train/test
        )
        
        print(f"\nTraining set size: {X_train.shape[0]}")
        print(f"Testing set size: {X_test.shape[0]}")
        
        # Scale features to have mean=0 and std=1 (improves model performance)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("[+] Features scaled using StandardScaler")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self.scaler

