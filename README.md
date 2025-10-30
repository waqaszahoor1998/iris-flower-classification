# Iris Flower Classification

A machine learning project to classify iris flowers into their species based on petal length, petal width, sepal length, and sepal width.

## Dataset

The Iris dataset is a classic machine learning dataset containing 150 samples of iris flowers with the following features:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

The dataset has three classes:
- Setosa
- Versicolor
- Virginica

**Note:** The script automatically saves the dataset as `iris_dataset.csv` for easy access and inspection.

## Requirements

Install the required packages using:

```bash
pip install -r requirements.txt
```

**Note:** If you want to download the Kaggle dataset automatically, you need to set up Kaggle API credentials. See `KAGGLE_SETUP.md` for detailed instructions.

Alternatively, you can manually download the dataset from https://www.kaggle.com/datasets/arshid/iris-flower-dataset and save it as `iris_dataset_kaggle.csv` in the project directory.

## Usage

Run the main script:

```bash
python main.py
```

Or run the original single-file script:

```bash
python iris_classification.py
```

## Project Structure

```
├── main.py                  # Main entry point
├── dataset.py               # Dataset loading and exploration
├── preprocessor.py          # Data preprocessing and scaling
├── trainer.py              # Model training
├── evaluator.py            # Model evaluation and metrics
├── visualizer.py           # Visualization generation
├── iris_classification.py  # Original single-file version
└── README.md
```

## Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules
  - `dataset.py`: Data loading and exploration
  - `preprocessor.py`: Data preprocessing with stratified split
  - `trainer.py`: Model training with optimized parameters
  - `evaluator.py`: Model evaluation and metrics calculation
  - `visualizer.py`: Visualization generation
  - `main.py`: Main orchestration
- **Comprehensive Comments**: Well-documented code with detailed docstrings and inline comments
- **Efficient Implementation**: Optimized model parameters for better performance
  - Random Forest: max_depth=10 to prevent overfitting, n_jobs=-1 for parallel processing
  - SVM: Optimized C parameter and gamma scaling
  - Logistic Regression: liblinear solver optimized for small datasets
- **Data Exploration**: Automatic data loading and exploration
- **Data Preprocessing**: Feature scaling using StandardScaler with stratified split
- **Multiple Models**: Training and evaluation of three different machine learning models:
  - Random Forest Classifier (optimized with max_depth constraint)
  - Support Vector Machine (SVM) with RBF kernel
  - Logistic Regression with liblinear solver
- **Model Evaluation**: Comprehensive accuracy metrics and classification reports
- **Visualization**: Automatic generation of confusion matrices and accuracy comparison charts

## Output

The script will generate:
1. `iris_dataset.csv`: The complete Iris dataset in CSV format (150 samples)
2. `confusion_matrices.png`: Confusion matrices for all three models
3. `accuracy_comparison.png`: Bar chart comparing training and test accuracies

## Results

The script will display:
- Dataset statistics and information
- Training and test accuracies for each model
- Detailed classification reports
- Summary of the best performing model

## Model Performance

All three models typically achieve excellent accuracy (usually 95%+ on test data) due to the well-separated nature of the Iris dataset.

