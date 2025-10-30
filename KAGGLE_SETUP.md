# Using Kaggle Iris Dataset

## Option 1: Using Kaggle API (Recommended)

### Step 1: Install Kaggle API
```bash
pip install kaggle
```

### Step 2: Set Up Kaggle Credentials
1. Go to https://www.kaggle.com/settings
2. Scroll down to the 'API' section
3. Click 'Create New Token' - this downloads `kaggle.json`
4. On Windows, place the file in: `C:\Users\<your_username>\.kaggle\`
5. On Linux/Mac, place it in: `~/.kaggle/`

### Step 3: Download the Dataset
```bash
python download_kaggle_dataset.py
```

This will:
- Download the dataset from Kaggle
- Extract and prepare it
- Save it as `iris_dataset_kaggle.csv`

## Option 2: Manual Download

### Step 1: Download from Kaggle
1. Visit: https://www.kaggle.com/datasets/arshid/iris-flower-dataset
2. Click the "Download" button
3. Extract the ZIP file

### Step 2: Place CSV File
1. Find the CSV file in the extracted folder
2. Copy it to the project directory
3. Rename it to `iris_dataset_kaggle.csv`

### Step 3: Run the Project
```bash
python main.py
```

The script will automatically detect and use the Kaggle dataset if `iris_dataset_kaggle.csv` exists, otherwise it will use the sklearn built-in dataset.

## How It Works

The project supports both datasets:

- **Default**: Uses sklearn's built-in Iris dataset (always works)
- **Kaggle**: If `iris_dataset_kaggle.csv` exists, uses that instead

The code automatically detects which dataset to use based on file existence.

## Dataset Comparison

### sklearn Dataset
- 150 samples (built-in)
- Standard format
- Always available

### Kaggle Dataset
- Same 150 samples from different source
- May have slight formatting differences
- Confirms data consistency across sources

Both datasets will produce similar results since they contain the same Iris flower measurements.

