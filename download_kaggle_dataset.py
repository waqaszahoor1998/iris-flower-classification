"""
Kaggle Dataset Download Script
Downloads the Iris Flower dataset from Kaggle and prepares it for use.
"""

import os
import pandas as pd
from zipfile import ZipFile
import json

def download_kaggle_dataset():
    """
    Download the Iris Flower dataset from Kaggle.
    
    Requirements:
    - Kaggle API credentials (kaggle.json) in ~/.kaggle/
    - kaggle package installed: pip install kaggle
    """
    try:
        import kaggle
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        print("=" * 60)
        print("DOWNLOADING KAGGLE DATASET")
        print("=" * 60)
        
        # Initialize Kaggle API
        api = KaggleApi()
        api.authenticate()
        
        # Dataset identifier
        dataset_name = 'arshid/iris-flower-dataset'
        
        print(f"\nDownloading dataset: {dataset_name}")
        
        # Create data directory if it doesn't exist
        os.makedirs('kaggle_data', exist_ok=True)
        
        # Download dataset
        api.dataset_download_files(dataset_name, path='kaggle_data', unzip=True)
        
        print("\n[SUCCESS] Dataset downloaded successfully!")
        
        # Load and prepare the dataset
        prepare_kaggle_dataset()
        
    except ImportError:
        print("\n[ERROR] kaggle package not installed.")
        print("Install it using: pip install kaggle")
        print("\nThen set up Kaggle API credentials:")
        print("1. Go to https://www.kaggle.com/settings")
        print("2. Scroll down to 'API' section")
        print("3. Click 'Create New Token' to download kaggle.json")
        print("4. Place kaggle.json in ~/.kaggle/ (Windows: C:\\Users\\<username>\\.kaggle\\)")
        
    except Exception as e:
        print(f"\n[ERROR] Failed to download dataset: {str(e)}")
        print("\nManually download steps:")
        print("1. Go to: https://www.kaggle.com/datasets/arshid/iris-flower-dataset")
        print("2. Click 'Download' button")
        print("3. Extract the ZIP file")
        print("4. Place the CSV file in the project directory")

def prepare_kaggle_dataset():
    """Load and prepare the Kaggle dataset."""
    print("\n" + "=" * 60)
    print("PREPARING KAGGLE DATASET")
    print("=" * 60)
    
    # Look for CSV files in kaggle_data directory
    csv_files = [f for f in os.listdir('kaggle_data') if f.endswith('.csv')]
    
    if not csv_files:
        print("\n[ERROR] No CSV files found in kaggle_data directory")
        return
    
    # Load the first CSV file found
    csv_file = os.path.join('kaggle_data', csv_files[0])
    print(f"\nLoading: {csv_file}")
    
    df = pd.read_csv(csv_file)
    
    print(f"Dataset shape: {df.shape}")
    print("\nFirst few rows:")
    print(df.head())
    
    print("\nColumn names:")
    print(df.columns.tolist())
    
    # Check for iris dataset column names (various formats)
    possible_id_cols = ['id', 'Id', 'ID']
    possible_species_cols = ['species', 'Species', 'variety', 'Variety', 'class', 'Class']
    
    # Remove ID column if present
    for col in possible_id_cols:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"\nRemoved ID column: {col}")
    
    # Standardize column names
    df = standardize_column_names(df)
    
    # Save as iris_dataset.csv
    output_file = 'iris_dataset_kaggle.csv'
    df.to_csv(output_file, index=False)
    print(f"\n[SUCCESS] Dataset saved as {output_file}")
    
    return df

def standardize_column_names(df):
    """
    Standardize column names to match expected format.
    
    Args:
        df: DataFrame with iris data
        
    Returns:
        DataFrame with standardized column names
    """
    # Map common variations to standard names
    column_mapping = {
        'sepallengthcm': 'sepal length (cm)',
        'sepal length (cm)': 'sepal length (cm)',
        'sepal_length': 'sepal length (cm)',
        'sepallength': 'sepal length (cm)',
        
        'sepalwidthcm': 'sepal width (cm)',
        'sepal width (cm)': 'sepal width (cm)',
        'sepal_width': 'sepal width (cm)',
        'sepalwidth': 'sepal width (cm)',
        
        'petallengthcm': 'petal length (cm)',
        'petal length (cm)': 'petal length (cm)',
        'petal_length': 'petal length (cm)',
        'petallength': 'petal length (cm)',
        
        'petalwidthcm': 'petal width (cm)',
        'petal width (cm)': 'petal width (cm)',
        'petal_width': 'petal width (cm)',
        'petalwidth': 'petal width (cm)',
        
        'species': 'species',
        'Species': 'species',
        'variety': 'species',
        'Variety': 'species',
        'class': 'species',
        'Class': 'species'
    }
    
    # Rename columns
    df = df.rename(columns=column_mapping)
    
    return df

if __name__ == "__main__":
    download_kaggle_dataset()

