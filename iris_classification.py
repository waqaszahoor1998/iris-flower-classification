"""
Iris Flower Classification
This script builds a machine learning model to classify iris flowers based on 
petal length, petal width, sepal length, and sepal width.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

def load_and_save_dataset():
    """Load the Iris dataset and save it as CSV."""
    print("=" * 60)
    print("DATASET LOADING AND SAVING")
    print("=" * 60)
    
    # Load the Iris dataset
    iris = load_iris()
    
    # Create a DataFrame for easier manipulation
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    # Save dataset to CSV
    df.to_csv('iris_dataset.csv', index=False)
    print("\n[+] Dataset saved as 'iris_dataset.csv'")
    print(f"[+] Dataset contains {df.shape[0]} samples with {df.shape[1]-2} features")
    
    return iris, df

def explore_dataset(df):
    """Explore the Iris dataset."""
    print("\n" + "=" * 60)
    print("DATASET EXPLORATION")
    print("=" * 60)
    
    print("\nDataset Shape:", df.shape)
    print("\nFirst 10 rows:")
    print(df.head(10))
    print("\nDataset Info:")
    print(df.info())
    print("\nBasic Statistics:")
    print(df.describe())
    print("\nClass Distribution:")
    print(df['species'].value_counts())
    
    return df

def preprocess_data(iris):
    """Preprocess the data for machine learning."""
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)
    
    # Split features and target
    X = iris.data
    y = iris.target
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nFeatures scaled using StandardScaler")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train multiple models and evaluate their performance."""
    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 60)
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(kernel='rbf', random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{name}:")
        print("-" * 40)
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate accuracies
        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_test_pred, 
                                   target_names=['setosa', 'versicolor', 'virginica']))
        
        results[name] = {
            'model': model,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'predictions': y_test_pred
        }
    
    return results

def plot_results(y_test, results):
    """Plot confusion matrices for all models."""
    print("\n" + "=" * 60)
    print("VISUALIZATION")
    print("=" * 60)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, (name, result) in enumerate(results.items()):
        cm = confusion_matrix(y_test, result['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['setosa', 'versicolor', 'virginica'],
                   yticklabels=['setosa', 'versicolor', 'virginica'])
        axes[idx].set_title(f'{name}\nAccuracy: {result["test_accuracy"]:.4f}')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrices saved as 'confusion_matrices.png'")
    
    # Plot accuracy comparison
    plt.figure(figsize=(10, 6))
    models = list(results.keys())
    train_accs = [results[m]['train_accuracy'] for m in models]
    test_accs = [results[m]['test_accuracy'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    plt.bar(x - width/2, train_accs, width, label='Training Accuracy', color='skyblue')
    plt.bar(x + width/2, test_accs, width, label='Test Accuracy', color='lightcoral')
    
    plt.xlabel('Models')
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Comparison')
    plt.xticks(x, models, rotation=15, ha='right')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.ylim([0.85, 1.0])
    
    plt.tight_layout()
    plt.savefig('accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print("Accuracy comparison saved as 'accuracy_comparison.png'")

def display_accuracy_summary(results):
    """Display a clear accuracy summary."""
    print("\n" + "=" * 60)
    print("ACCURACY RESULTS")
    print("=" * 60)
    
    print("\n" + "-" * 60)
    print(f"{'Model':<25} {'Training Accuracy':<20} {'Test Accuracy':<20}")
    print("-" * 60)
    
    for name, result in results.items():
        print(f"{name:<25} {result['train_accuracy']:<20.4f} {result['test_accuracy']:<20.4f}")
    
    print("-" * 60)
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['test_accuracy'])
    best_accuracy = results[best_model_name]['test_accuracy']
    
    print(f"\n[BEST MODEL] {best_model_name}")
    print(f"[ACCURACY] {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    print("=" * 60)

def main():
    """Main function to run the Iris classification pipeline."""
    print("\n" + "=" * 60)
    print("IRIS FLOWER CLASSIFICATION PROJECT")
    print("=" * 60)
    
    # 1. Load and save dataset
    iris, df = load_and_save_dataset()
    
    # 2. Explore dataset
    explore_dataset(df)
    
    # 3. Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(iris)
    
    # 4. Train and evaluate models
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # 5. Display accuracy summary
    display_accuracy_summary(results)
    
    # 6. Plot results
    plot_results(y_test, results)
    
    print("\n[SUCCESS] All models trained and evaluated successfully!")
    print("[SUCCESS] Dataset saved as 'iris_dataset.csv'")
    print("[SUCCESS] Visualizations saved as PNG files")
    print("=" * 60)

if __name__ == "__main__":
    main()

