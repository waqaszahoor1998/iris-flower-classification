# Quick Start Guide - Using Kaggle Iris Dataset

## Download the Kaggle Dataset

### Method 1: Download via Python Script

1. **Install Kaggle package** (if not already installed):
   ```bash
   pip install kaggle
   ```

2. **Set up Kaggle credentials**:
   - Go to https://www.kaggle.com/settings
   - Click "Create New Token" in the API section
   - This downloads `kaggle.json`
   - Place it in: `C:\Users\<your_username>\.kaggle\` (Windows) or `~/.kaggle/` (Linux/Mac)

3. **Run the download script**:
   ```bash
   python download_kaggle_dataset.py
   ```

### Method 2: Manual Download

1. Visit the dataset page: https://www.kaggle.com/datasets/arshid/iris-flower-dataset
2. Click the "Download" button
3. Extract the ZIP file
4. Find the CSV file in the extracted folder
5. Copy it to the project directory and rename it to: `iris_dataset_kaggle.csv`

## Run the Project

Once you have the dataset file (`iris_dataset_kaggle.csv`), simply run:

```bash
python main.py
```

The script will automatically:
- Detect the Kaggle dataset file
- Use it instead of the sklearn built-in dataset
- Train and evaluate all models
- Generate visualizations

## Dataset Source Comparison

Both datasets contain the same Iris flower data (150 samples):
- **sklearn dataset**: Built into the scikit-learn library
- **Kaggle dataset**: Downloaded from Kaggle

The project automatically uses Kaggle data if `iris_dataset_kaggle.csv` exists, otherwise it uses the sklearn built-in dataset.

## Files Generated

After running, you'll have:
- `iris_dataset.csv` - Processed dataset from sklearn
- `iris_dataset_kaggle.csv` - Dataset from Kaggle (if downloaded)
- `confusion_matrices.png` - Confusion matrices for all models
- `accuracy_comparison.png` - Accuracy comparison chart

## Troubleshooting

**If Kaggle API doesn't work:**
- Use Method 2 (manual download) instead
- The project will work fine with either dataset source

**If you see "Kaggle file not found":**
- The system automatically falls back to sklearn dataset
- This is normal and the project will still work

