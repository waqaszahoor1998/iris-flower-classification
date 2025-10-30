"""
Evaluation Module
Handles model evaluation and accuracy reporting.
"""

from sklearn.metrics import confusion_matrix


class ModelEvaluator:
    """Class to handle model evaluation operations."""
    
    @staticmethod
    def display_accuracy_summary(results):
        """
        Display a formatted accuracy summary table.
        
        Args:
            results (dict): Dictionary containing model results
        """
        print("\n" + "=" * 60)
        print("ACCURACY RESULTS SUMMARY")
        print("=" * 60)
        
        print("\n" + "-" * 65)
        print(f"{'Model':<30} {'Training Accuracy':<20} {'Test Accuracy':<20}")
        print("-" * 65)
        
        # Display results for each model
        for name, result in results.items():
            print(f"{name:<30} {result['train_accuracy']:<20.4f} {result['test_accuracy']:<20.4f}")
        
        print("-" * 65)
        
        # Find best model based on test accuracy
        best_model_name = max(results.keys(), key=lambda k: results[k]['test_accuracy'])
        best_accuracy = results[best_model_name]['test_accuracy']
        
        print(f"\n[BEST MODEL] {best_model_name}")
        print(f"[ACCURACY] {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
        print("=" * 60)
        
        return best_model_name, best_accuracy
    
    @staticmethod
    def calculate_confusion_matrices(y_test, results):
        """
        Calculate confusion matrices for all models.
        
        Args:
            y_test: True test labels
            results (dict): Dictionary containing model results
            
        Returns:
            dict: Dictionary with confusion matrices for each model
        """
        confusion_matrices = {}
        
        for name, result in results.items():
            cm = confusion_matrix(y_test, result['predictions'])
            confusion_matrices[name] = cm
        
        return confusion_matrices
    
    @staticmethod
    def compare_models(results):
        """
        Compare all models and return comparison metrics.
        
        Args:
            results (dict): Dictionary containing model results
            
        Returns:
            dict: Comparison metrics
        """
        comparison = {
            'best_model': max(results.keys(), key=lambda k: results[k]['test_accuracy']),
            'worst_model': min(results.keys(), key=lambda k: results[k]['test_accuracy']),
            'highest_accuracy': max([r['test_accuracy'] for r in results.values()]),
            'lowest_accuracy': min([r['test_accuracy'] for r in results.values()]),
            'average_accuracy': sum([r['test_accuracy'] for r in results.values()]) / len(results)
        }
        
        return comparison

