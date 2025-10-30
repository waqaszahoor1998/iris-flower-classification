# Iris Flower Classification Project - Overview

## What This Project Is About

This project is a machine learning classification system that automatically identifies the species of iris flowers based on four physical measurements: sepal length, sepal width, petal length, and petal width.

## The Iris Dataset

### Dataset Description

The Iris dataset is one of the most famous datasets in machine learning. It contains information about 150 iris flowers from three different species:

1. **Setosa** - 50 flowers
2. **Versicolor** - 50 flowers  
3. **Virginica** - 50 flowers

### Features (Measurements in centimeters)

Each flower in the dataset has four measurements:
- **Sepal Length**: Length of the outer leaves (sepals)
- **Sepal Width**: Width of the outer leaves (sepals)
- **Petal Length**: Length of the inner colorful leaves (petals)
- **Petal Width**: Width of the inner colorful leaves (petals)

### Why This Dataset?

The Iris dataset is ideal for learning machine learning because:
- Small and manageable (150 samples)
- Clean data with no missing values
- Clear patterns between features and species
- Well-known benchmarks for comparison
- Simple enough to understand, complex enough to be interesting

## What We Are Doing

### Step 1: Load and Explore Data
We load the Iris dataset from sklearn and save it as a CSV file (iris_dataset.csv) for easy inspection. We examine:
- Dataset shape and size
- First few rows of data
- Statistical summary (mean, median, standard deviation)
- Distribution of flower species

### Step 2: Data Preprocessing
We prepare the data for machine learning:
- **Split Data**: Divide into training (120 samples) and testing (30 samples) sets
- **Scale Features**: Normalize measurements so all features have similar ranges using StandardScaler
- **Stratified Split**: Ensures each species is represented proportionally in both training and testing sets

### Step 3: Train Models
We train three different machine learning models:

#### Model 1: Random Forest
- Uses multiple decision trees (100 trees)
- Combines predictions from all trees for better accuracy
- Good at finding complex patterns
- Tuned to prevent overfitting with max_depth=10

#### Model 2: Support Vector Machine (SVM)
- Finds the best boundary to separate different species
- Uses RBF (Radial Basis Function) kernel for non-linear patterns
- Optimized for this specific problem

#### Model 3: Logistic Regression
- Uses statistical method to predict probabilities
- Fast and interpretable
- Uses liblinear solver for efficiency

### Step 4: Evaluate Models
We test each model's performance:
- **Training Accuracy**: How well the model learned from training data
- **Test Accuracy**: How well the model performs on unseen data
- **Classification Report**: Detailed metrics for each species (precision, recall, F1-score)
- **Confusion Matrix**: Shows exactly which species were confused

### Step 5: Visualize Results
We create visualizations:
- **Confusion Matrices**: Shows prediction accuracy for each species
- **Accuracy Comparison Chart**: Bar chart comparing all three models

## What We Are Calculating

### 1. Accuracy
**Definition**: The percentage of flowers correctly identified

**Calculation**: (Number of correct predictions / Total predictions) × 100

**Example**: If a model correctly identifies 29 out of 30 flowers, accuracy = 29/30 = 96.67%

### 2. Training Accuracy
How well the model learned from the 120 training samples. High training accuracy means the model understood the patterns in the data.

### 3. Test Accuracy  
How well the model performs on the 30 test samples it has never seen before. This tells us if the model will work in real-world scenarios.

### 4. Precision
For each species, how many of the flowers we predicted as that species were actually that species.

Example for versicolor: If we predicted 10 flowers as versicolor, but 9 were actually versicolor, precision = 9/10 = 90%

### 5. Recall
For each species, how many of the actual flowers of that species we correctly identified.

Example for versicolor: If there are 10 actual versicolor flowers, and we correctly identified 9, recall = 9/10 = 90%

### 6. F1-Score
A balance between precision and recall. It's the harmonic mean of precision and recall.

Formula: F1 = 2 × (precision × recall) / (precision + recall)

### 7. Confusion Matrix
A table showing the relationship between actual species and predicted species:

```
                    Predicted
Actual        Setosa  Versicolor  Virginica
Setosa          10        0         0
Versicolor       1        9         0
Virginica        0        1         9
```

This shows:
- 10 setosa flowers correctly predicted
- 9 versicolor flowers correctly predicted (1 missed)
- 9 virginica flowers correctly predicted (1 missed)

## Project Results

### Best Model
**Support Vector Machine (SVM)** with 96.67% test accuracy

### All Models Performance
- Support Vector Machine: 96.67% accuracy
- Random Forest: 90.00% accuracy
- Logistic Regression: 93.33% accuracy

### What This Means
The SVM model can correctly identify iris flower species 96.67% of the time, which means out of 100 flowers, it would correctly identify approximately 97 of them based solely on their sepal and petal measurements.

## How to Use This Project

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Main Script**
   ```bash
   python main.py
   ```

3. **View Results**
   - Check iris_dataset.csv to see the data
   - View confusion_matrices.png and accuracy_comparison.png for visualizations
   - Read the console output for detailed metrics

## Project Files

- `main.py` - Main entry point
- `dataset.py` - Loads and explores the dataset
- `preprocessor.py` - Preprocesses the data
- `trainer.py` - Trains the machine learning models
- `evaluator.py` - Evaluates model performance
- `visualizer.py` - Creates charts and graphs
- `iris_dataset.csv` - The dataset file
- `README.md` - Project documentation

## Real-World Application

This project demonstrates a real-world pattern:
1. Collect data with measurements
2. Use machine learning to find patterns
3. Build a model that makes predictions
4. Evaluate how accurate the predictions are
5. Use the best model for future predictions

Similar systems are used for:
- Medical diagnosis (identifying diseases from symptoms)
- Image recognition (identifying objects in photos)
- Speech recognition (converting speech to text)
- Recommendation systems (suggesting products)
- Fraud detection (identifying suspicious transactions)

