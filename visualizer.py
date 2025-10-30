"""
Visualization Module
Handles plotting and visualization of model results.
"""

import os
# Set environment variable to prevent Tkinter from initializing
os.environ['MPLBACKEND'] = 'Agg'

import matplotlib
# Set non-interactive backend to avoid Tkinter issues on Windows
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100


class ModelVisualizer:
    """Class to handle visualization operations."""
    
    @staticmethod
    def plot_confusion_matrices(y_test, results, filename='confusion_matrices.png'):
        """
        Create and save confusion matrices for all models.
        
        Args:
            y_test: True test labels
            results (dict): Dictionary containing model results
            filename (str): Name of the output file
        """
        print("\n" + "=" * 60)
        print("VISUALIZATION - Confusion Matrices")
        print("=" * 60)
        
        from evaluator import ModelEvaluator
        
        # Get confusion matrices
        confusion_matrices = ModelEvaluator.calculate_confusion_matrices(y_test, results)
        
        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Plot each confusion matrix
        for idx, (name, cm) in enumerate(confusion_matrices.items()):
            sns.heatmap(
                cm, 
                annot=True,  # Show numbers in cells
                fmt='d',  # Integer format
                cmap='Blues', 
                ax=axes[idx],
                xticklabels=['setosa', 'versicolor', 'virginica'],
                yticklabels=['setosa', 'versicolor', 'virginica']
            )
            axes[idx].set_title(f'{name}\nAccuracy: {results[name]["test_accuracy"]:.4f}')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n[+] Confusion matrices saved as '{filename}'")
        plt.close()
    
    @staticmethod
    def plot_accuracy_comparison(results, filename='accuracy_comparison.png'):
        """
        Create and save accuracy comparison bar chart.
        
        Args:
            results (dict): Dictionary containing model results
            filename (str): Name of the output file
        """
        print("\n" + "=" * 60)
        print("VISUALIZATION - Accuracy Comparison")
        print("=" * 60)
        
        import numpy as np
        
        # Extract model names and accuracies
        models = list(results.keys())
        train_accs = [results[m]['train_accuracy'] for m in models]
        test_accs = [results[m]['test_accuracy'] for m in models]
        
        # Create bar chart
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, train_accs, width, label='Training Accuracy', color='skyblue')
        bars2 = ax.bar(x + width/2, test_accs, width, label='Test Accuracy', color='lightcoral')
        
        # Customize chart
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha='right')
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0.75, 1.05])
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"[+] Accuracy comparison saved as '{filename}'")
        plt.close()
    
    @staticmethod
    def plot_dataset_features(df, filename='dataset_features.png'):
        """
        Create feature distribution plots by species.
        
        Args:
            df (pandas.DataFrame): Dataset with features and species
            filename (str): Name of the output file
        """
        print("\n" + "=" * 60)
        print("VISUALIZATION - Dataset Feature Distributions")
        print("=" * 60)
        
        # Create subplots for each feature
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Feature Distributions by Species', fontsize=16, fontweight='bold')
        
        features = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
        
        for idx, feature in enumerate(features):
            row = idx // 2
            col = idx % 2
            
            # Plot distribution for each species
            for species in df['species'].unique():
                data = df[df['species'] == species][feature]
                axes[row, col].hist(data, alpha=0.6, label=species, bins=15)
            
            axes[row, col].set_title(feature)
            axes[row, col].set_xlabel('Value (cm)')
            axes[row, col].set_ylabel('Frequency')
            axes[row, col].legend()
            axes[row, col].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"[+] Feature distributions saved as '{filename}'")
        plt.close()
    
    @staticmethod
    def plot_pairplot(df, filename='pairplot.png'):
        """
        Create pairplot showing relationships between features.
        
        Args:
            df (pandas.DataFrame): Dataset with features and species
            filename (str): Name of the output file
        """
        print("\n" + "=" * 60)
        print("VISUALIZATION - Feature Pair Plot")
        print("=" * 60)
        
        # Select only feature columns and species
        feature_cols = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)', 'species']
        df_subset = df[feature_cols]
        
        # Create pair plot
        g = sns.pairplot(df_subset, hue='species', height=2, aspect=1.2)
        g.fig.suptitle('Feature Pair Plot - Iris Dataset', fontsize=14, fontweight='bold', y=1.02)
        g.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"[+] Pair plot saved as '{filename}'")
        plt.close()
    
    @staticmethod
    def plot_feature_importance(results, filename='feature_importance.png'):
        """
        Create feature importance plot for Random Forest model.
        
        Args:
            results (dict): Dictionary containing model results
            filename (str): Name of the output file
        """
        print("\n" + "=" * 60)
        print("VISUALIZATION - Feature Importance")
        print("=" * 60)
        
        import numpy as np
        
        # Get Random Forest model
        if 'Random Forest' not in results:
            print("[+] Skipping feature importance - Random Forest not found")
            return
        
        rf_model = results['Random Forest']['model']
        feature_names = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
        
        # Get feature importances
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Create bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(range(len(importances)), importances[indices], color='steelblue')
        ax.set_xlabel('Features', fontsize=12)
        ax.set_ylabel('Importance', fontsize=12)
        ax.set_title('Random Forest - Feature Importance', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(feature_names)))
        ax.set_xticklabels([feature_names[i] for i in indices], rotation=15, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"[+] Feature importance saved as '{filename}'")
        plt.close()
    
    @staticmethod
    def plot_correlation_heatmap(df, filename='correlation_heatmap.png'):
        """
        Create correlation heatmap for features.
        
        Args:
            df (pandas.DataFrame): Dataset with features
            filename (str): Name of the output file
        """
        print("\n" + "=" * 60)
        print("VISUALIZATION - Feature Correlation Heatmap")
        print("=" * 60)
        
        # Select only numerical feature columns
        feature_cols = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
        corr_data = df[feature_cols].corr()
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_data, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   fmt='.2f', annot_kws={'size': 12})
        plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"[+] Correlation heatmap saved as '{filename}'")
        plt.close()
    
    @staticmethod
    def create_all_visualizations(y_test, results, df=None):
        """
        Create all visualizations.
        
        Args:
            y_test: True test labels
            results (dict): Dictionary containing model results
            df (pandas.DataFrame): Optional dataset for additional visualizations
        """
        ModelVisualizer.plot_confusion_matrices(y_test, results)
        ModelVisualizer.plot_accuracy_comparison(results)
        ModelVisualizer.plot_feature_importance(results)
        
        if df is not None:
            ModelVisualizer.plot_dataset_features(df)
            ModelVisualizer.plot_pairplot(df)
            ModelVisualizer.plot_correlation_heatmap(df)

