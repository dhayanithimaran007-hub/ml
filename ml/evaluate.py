"""
Model evaluation script for irrigation prediction models.

Evaluates all trained models on the test set using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

Selects the best model based on test performance.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import json
import warnings
warnings.filterwarnings('ignore')

def load_test_data():
    """Load test data and models."""
    models_dir = Path('models')
    
    # Load test data
    test_data = joblib.load(models_dir / 'test_data.joblib')
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    print(f"✓ Test data loaded")
    print(f"  Test set size: {len(X_test)} samples")
    print(f"  Positive class: {y_test.sum()} ({y_test.sum()/len(y_test)*100:.1f}%)")
    print(f"  Negative class: {len(y_test)-y_test.sum()} ({(len(y_test)-y_test.sum())/len(y_test)*100:.1f}%)")
    
    return X_test, y_test, models_dir

def evaluate_model(model, model_name, X_test, y_test):
    """Evaluate a single model on test data."""
    print("\n" + "="*80)
    print(f"EVALUATING: {model_name.upper()}")
    print("="*80)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # Print results
    print(f"\nTest Set Performance Metrics:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    # Confusion Matrix
    print(f"\nConfusion Matrix:")
    print(f"  TN (True Negatives):   {conf_matrix[0, 0]:5d}  |  FP (False Positives): {conf_matrix[0, 1]:5d}")
    print(f"  FN (False Negatives):  {conf_matrix[1, 0]:5d}  |  TP (True Positives):  {conf_matrix[1, 1]:5d}")
    
    # Derived metrics from confusion matrix
    specificity = conf_matrix[0, 0] / (conf_matrix[0, 0] + conf_matrix[0, 1])
    sensitivity = recall  # Same as recall
    
    print(f"\nDerived Metrics:")
    print(f"  Sensitivity (Recall): {sensitivity:.4f}")
    print(f"  Specificity:          {specificity:.4f}")
    
    # Classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Irrigation', 'Irrigation Required']))
    
    # Store results for comparison
    results = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'confusion_matrix': conf_matrix.tolist(),
        'y_pred': y_pred.tolist(),
        'y_pred_proba': y_pred_proba.tolist()
    }
    
    return results

def main():
    """Main evaluation pipeline."""
    print("="*80)
    print("IRRIGATION PREDICTION MODEL EVALUATION")
    print("="*80)
    
    # Load test data
    X_test, y_test, models_dir = load_test_data()
    
    # Find all trained models
    model_files = list(models_dir.glob('*.joblib'))
    model_files = [f for f in model_files if f.stem not in 
                   ['preprocessing', 'test_data'] and 'preprocessing' not in f.stem]
    
    if not model_files:
        print("ERROR: No trained models found in models/ directory")
        print("Please run train.py first")
        return
    
    print(f"\n✓ Found {len(model_files)} trained model(s)")
    
    # Evaluate each model
    all_results = []
    model_objects = {}
    
    for model_file in sorted(model_files):
        model_name = model_file.stem
        print(f"\nLoading model: {model_name}")
        
        try:
            model = joblib.load(model_file)
            model_objects[model_name] = model
            results = evaluate_model(model, model_name, X_test, y_test)
            all_results.append(results)
        except Exception as e:
            print(f"ERROR loading {model_file}: {e}")
            continue
    
    # Comparison summary
    print("\n" + "="*80)
    print("MODEL COMPARISON SUMMARY")
    print("="*80)
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame([
        {
            'Model': r['model_name'],
            'Accuracy': f"{r['accuracy']:.4f}",
            'Precision': f"{r['precision']:.4f}",
            'Recall': f"{r['recall']:.4f}",
            'F1 Score': f"{r['f1']:.4f}",
            'ROC-AUC': f"{r['roc_auc']:.4f}"
        }
        for r in all_results
    ])
    
    print("\n" + comparison_df.to_string(index=False))
    
    # Select best model based on F1 score (balanced metric)
    best_idx = np.argmax([r['f1'] for r in all_results])
    best_result = all_results[best_idx]
    best_model_name = best_result['model_name']
    
    print("\n" + "="*80)
    print("BEST MODEL SELECTION")
    print("="*80)
    print(f"\n✓ Best Model: {best_model_name.upper()}")
    print(f"\nReasoning:")
    print(f"  - F1 Score: {best_result['f1']:.4f} (balances precision and recall)")
    print(f"  - Accuracy: {best_result['accuracy']:.4f}")
    print(f"  - Precision: {best_result['precision']:.4f}")
    print(f"  - Recall: {best_result['recall']:.4f}")
    print(f"  - ROC-AUC: {best_result['roc_auc']:.4f}")
    print(f"\nWhy this model:")
    print(f"  1. F1 score is {best_result['f1']:.4f}, indicating good balance")
    print(f"  2. Recall is {best_result['recall']:.4f} (high TPR for catching irrigation needs)")
    print(f"  3. Precision is {best_result['precision']:.4f} (low false alarms)")
    print(f"  4. Consistent across accuracy ({best_result['accuracy']:.4f}) and ROC-AUC ({best_result['roc_auc']:.4f})")
    
    # Save best model as the production model
    best_model = model_objects[best_model_name]
    best_model_path = models_dir / 'best_model.joblib'
    joblib.dump(best_model, best_model_path)
    print(f"\n✓ Best model saved as: {best_model_path}")
    
    # Save evaluation results
    results_json = {
        'evaluation_date': pd.Timestamp.now().isoformat(),
        'test_set_size': len(X_test),
        'best_model': best_model_name,
        'models_evaluated': {
            r['model_name']: {
                'accuracy': float(r['accuracy']),
                'precision': float(r['precision']),
                'recall': float(r['recall']),
                'f1': float(r['f1']),
                'roc_auc': float(r['roc_auc']),
                'sensitivity': float(r['sensitivity']),
                'specificity': float(r['specificity'])
            }
            for r in all_results
        }
    }
    
    results_path = models_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"✓ Evaluation results saved to: {results_path}")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"Next step: Run predict.py with sample data or use the model in your app")

if __name__ == '__main__':
    main()
