"""
Main Module
Entry point for the Iris Flower Classification project.
Integrates all modules: dataset, preprocessing, training, evaluation, and visualization.
"""

import os
from dataset import IrisDataset
from preprocessor import DataPreprocessor
from trainer import ModelTrainer
from evaluator import ModelEvaluator
from visualizer import ModelVisualizer


def main():
    """
    Main function to run the complete Iris classification pipeline.
    
    Pipeline Steps:
    1. Load and save dataset
    2. Explore dataset
    3. Preprocess data (split and scale)
    4. Train models
    5. Evaluate models
    6. Create visualizations
    """
    print("\n" + "=" * 60)
    print("IRIS FLOWER CLASSIFICATION PROJECT")
    print("=" * 60)
    
    # Step 1: Load and save dataset
    # Check if Kaggle file exists
    kaggle_file = 'iris_dataset_kaggle.csv'
    use_kaggle = os.path.exists(kaggle_file)
    
    dataset = IrisDataset(use_kaggle=use_kaggle, kaggle_file=kaggle_file)
    iris, df = dataset.load_and_save()
    
    # Step 2: Explore dataset
    dataset.explore()
    
    # Step 3: Preprocess data (split train/test and scale features)
    preprocessor = DataPreprocessor(test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test, scaler = preprocessor.split_and_scale(iris)
    
    # Step 4: Train models
    trainer = ModelTrainer()
    results = trainer.train(X_train, X_test, y_train, y_test)
    
    # Step 5: Evaluate models and display accuracy summary
    evaluator = ModelEvaluator()
    best_model, best_accuracy = evaluator.display_accuracy_summary(results)
    
    # Step 6: Create visualizations
    visualizer = ModelVisualizer()
    visualizer.create_all_visualizations(y_test, results, df=df)
    
    # Final summary
    print("\n" + "=" * 60)
    print("PROJECT COMPLETE")
    print("=" * 60)
    print("\n[SUCCESS] All models trained and evaluated successfully!")
    print("[SUCCESS] Dataset saved as 'iris_dataset.csv'")
    print("[SUCCESS] Visualizations saved as PNG files")
    print(f"[SUCCESS] Best model: {best_model} ({best_accuracy*100:.2f}% accuracy)")
    print("=" * 60)


if __name__ == "__main__":
    main()

