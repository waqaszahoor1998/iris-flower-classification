"""
Model Training Module
Handles training of multiple machine learning models.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


class ModelTrainer:
    """Class to handle model training operations."""
    
    def __init__(self):
        """Initialize model trainer with predefined models."""
        # Define models with optimized parameters
        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100,  # Number of trees in the forest
                random_state=42,
                max_depth=10,  # Limit tree depth to prevent overfitting
                min_samples_split=2,
                n_jobs=-1  # Use all available CPU cores
            ),
            'Support Vector Machine': SVC(
                kernel='rbf',  # Radial Basis Function kernel
                random_state=42,
                C=1.0,  # Regularization parameter
                gamma='scale'
            ),
            'Logistic Regression': LogisticRegression(
                max_iter=1000,  # Maximum iterations for convergence
                random_state=42,
                solver='liblinear'  # Efficient solver for small datasets
            )
        }
    
    def train(self, X_train, X_test, y_train, y_test):
        """
        Train all models and evaluate their performance.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            
        Returns:
            dict: Dictionary containing results for each model
        """
        print("\n" + "=" * 60)
        print("MODEL TRAINING AND EVALUATION")
        print("=" * 60)
        
        results = {}
        
        # Train each model
        for name, model in self.models.items():
            print(f"\n{name}:")
            print("-" * 40)
            
            # Train the model on training data
            model.fit(X_train, y_train)
            print(f"[+] Model trained successfully")
            
            # Make predictions on both training and test sets
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            
            # Calculate accuracies
            train_accuracy = accuracy_score(y_train, y_train_pred)
            test_accuracy = accuracy_score(y_test, y_test_pred)
            
            print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
            print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
            
            # Print detailed classification report
            print(f"\nClassification Report:")
            print(classification_report(
                y_test, y_test_pred,
                target_names=['setosa', 'versicolor', 'virginica']
            ))
            
            # Store results
            results[name] = {
                'model': model,
                'train_accuracy': train_accuracy,
                'test_accuracy': test_accuracy,
                'predictions': y_test_pred
            }
        
        return results

