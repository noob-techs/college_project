# -*- coding: utf-8 -*-
"""
==================================================================
STEP 3: MODEL TRAINING & EVALUATION
==================================================================
This module trains and evaluates machine learning models:
- Logistic Regression
- Random Forest Classifier

Models are compared using multiple metrics:
- Accuracy
- Confusion Matrix
- Classification Report
- ROC-AUC Score

The best model is saved for later prediction.

Run: python model.py
==================================================================
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc,
)
from preprocess import preprocess_data


# ====================================================================
# MODEL TRAINING FUNCTIONS
# ====================================================================

def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression model.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features (scaled)
    y_train : np.ndarray
        Training labels
    
    Returns:
    --------
    model : LogisticRegression
        Trained model
    """
    print("[*] Training Logistic Regression...")
    
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced",  # Handle class imbalance
    )
    
    model.fit(X_train, y_train)
    
    print("[✓] Logistic Regression trained!")
    return model


def train_random_forest(X_train, y_train):
    """
    Train Random Forest Classifier.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features (scaled)
    y_train : np.ndarray
        Training labels
    
    Returns:
    --------
    model : RandomForestClassifier
        Trained model
    """
    print("[*] Training Random Forest...")
    
    model = RandomForestClassifier(
        n_estimators=200,  # Number of trees
        max_depth=10,  # Maximum tree depth
        min_samples_split=5,  # Minimum samples to split
        random_state=42,
        class_weight="balanced",  # Handle class imbalance
        n_jobs=-1,  # Use all processors
    )
    
    model.fit(X_train, y_train)
    
    print("[✓] Random Forest trained!")
    return model


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate model performance on test set.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_test : np.ndarray
        Test features
    y_test : np.ndarray
        Test labels
    model_name : str
        Name of the model for display
    
    Returns:
    --------
    results : dict
        Dictionary containing evaluation metrics
    """
    print(f"\n[*] Evaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    report = classification_report(
        y_test, y_pred,
        target_names=["Not Placed", "Placed"],
        output_dict=True,
        zero_division=0,
    )
    
    # Create results dictionary
    results = {
        "model": model,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba,
    }
    
    # Print results
    print(f"\n    Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"    ROC-AUC:   {roc_auc:.4f}")
    print(f"\n    Confusion Matrix:")
    print(f"        True Negatives:  {cm[0, 0]}")
    print(f"        False Positives: {cm[0, 1]}")
    print(f"        False Negatives: {cm[1, 0]}")
    print(f"        True Positives:  {cm[1, 1]}")
    
    print(f"\n{model_name} Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["Not Placed", "Placed"],
    ))
    
    return results


# ====================================================================
# VISUALIZATION FUNCTIONS
# ====================================================================

def plot_confusion_matrix(cm, model_name, filename=None):
    """
    Plot confusion matrix as heatmap.
    
    Parameters:
    -----------
    cm : np.ndarray
        Confusion matrix
    model_name : str
        Name of model
    filename : str or None
        Filename to save plot
    """
    plt.figure(figsize=(8, 6))
    
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Placed", "Placed"],
        yticklabels=["Not Placed", "Placed"],
        cbar_kws={"label": "Count"},
    )
    
    plt.title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight="bold")
    plt.ylabel("Actual", fontsize=12)
    plt.xlabel("Predicted", fontsize=12)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"[✓] Confusion matrix saved to '{filename}'")
    
    plt.close()


def plot_model_comparison(results_dict):
    """
    Plot model comparison (Accuracy and ROC-AUC).
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model results
    """
    models = list(results_dict.keys())
    accuracies = [results_dict[m]["accuracy"] * 100 for m in models]
    roc_aucs = [results_dict[m]["roc_auc"] * 100 for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, accuracies, width, label="Accuracy (%)",
                   color="#2196F3", alpha=0.8)
    bars2 = ax.bar(x + width/2, roc_aucs, width, label="ROC-AUC (×100)",
                   color="#4CAF50", alpha=0.8)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison: Accuracy vs ROC-AUC", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 105])
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
    print("[✓] Model comparison plot saved to 'model_comparison.png'")
    plt.close()


def plot_roc_curves(results_dict, y_test):
    """
    Plot ROC curves for all models.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model results
    y_test : np.ndarray
        Test labels
    """
    plt.figure(figsize=(10, 8))
    
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    
    for idx, (model_name, results) in enumerate(results_dict.items()):
        y_pred_proba = results["y_pred_proba"]
        
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color=colors[idx % len(colors)],
                lw=2, label=f"{model_name} (AUC = {roc_auc:.4f})")
    
    # Plot random classifier
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label="Random Classifier")
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves - Model Comparison", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    plt.savefig("roc_curves.png", dpi=300, bbox_inches="tight")
    print("[✓] ROC curves saved to 'roc_curves.png'")
    plt.close()


def plot_feature_importance(model, feature_names, filename=None):
    """
    Plot feature importance for Random Forest.
    
    Parameters:
    -----------
    model : RandomForestClassifier
        Trained Random Forest model
    feature_names : list
        List of feature names
    filename : str or None
        Filename to save plot
    """
    if not hasattr(model, "feature_importances_"):
        print("[-] Model does not have feature importances!")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 6))
    
    plt.bar(range(len(importances)), importances[indices], alpha=0.8,
           color="#2196F3")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices],
              rotation=45, ha="right")
    
    plt.xlabel("Features", fontsize=12)
    plt.ylabel("Importance", fontsize=12)
    plt.title("Feature Importance - Random Forest", fontsize=14, fontweight="bold")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        print(f"[✓] Feature importance plot saved to '{filename}'")
    
    plt.close()


# ====================================================================
# MAIN TRAINING PIPELINE
# ====================================================================

def train_and_compare_models(X_train, X_test, y_train, y_test,
                            feature_columns=None, save_best=True):
    """
    Complete model training and evaluation pipeline.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    X_test : np.ndarray
        Test features
    y_train : np.ndarray
        Training labels
    y_test : np.ndarray
        Test labels
    feature_columns : list or None
        List of feature names
    save_best : bool
        Whether to save the best model
    
    Returns:
    --------
    best_model : sklearn model
        Best trained model
    best_model_name : str
        Name of best model
    results : dict
        Dictionary with all results
    """
    
    print("\n" + "="*70)
    print("MODEL TRAINING & EVALUATION PIPELINE")
    print("="*70)
    
    # ====================================================================
    # Train Models
    # ====================================================================
    
    models = {
        "Logistic Regression": train_logistic_regression(X_train, y_train),
        "Random Forest": train_random_forest(X_train, y_train),
    }
    
    # ====================================================================
    # Evaluate Models
    # ====================================================================
    
    print("\n" + "-"*70)
    print("MODEL EVALUATION")
    print("-"*70)
    
    results = {}
    for model_name, model in models.items():
        results[model_name] = evaluate_model(model, X_test, y_test, model_name)
    
    # ====================================================================
    # Select Best Model
    # ====================================================================
    
    print("\n" + "-"*70)
    print("SELECTING BEST MODEL")
    print("-"*70)
    
    best_model_name = max(results, key=lambda x: results[x]["roc_auc"])
    best_model = results[best_model_name]["model"]
    best_roc_auc = results[best_model_name]["roc_auc"]
    
    print(f"\n[✓] Best Model: {best_model_name}")
    print(f"    ROC-AUC Score: {best_roc_auc:.4f}")
    
    # ====================================================================
    # Create Visualizations
    # ====================================================================
    
    print("\n" + "-"*70)
    print("CREATING VISUALIZATIONS")
    print("-"*70)
    
    # Confusion matrices
    for model_name, model_results in results.items():
        filename = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        plot_confusion_matrix(
            model_results["confusion_matrix"],
            model_name,
            filename=filename
        )
    
    # Model comparison
    plot_model_comparison(results)
    
    # ROC curves
    plot_roc_curves(results, y_test)
    
    # Feature importance (if Random Forest is best)
    if best_model_name == "Random Forest" and feature_columns:
        plot_feature_importance(
            best_model,
            feature_columns,
            filename="feature_importance.png"
        )
    
    # ====================================================================
    # Save Best Model
    # ====================================================================
    
    if save_best:
        print("\n[*] Saving best model...")
        with open("best_model.pkl", "wb") as f:
            pickle.dump(best_model, f)
        print("    Saved to 'best_model.pkl'")
    
    print("\n" + "="*70)
    print("MODEL TRAINING COMPLETE!")
    print("="*70)
    
    return best_model, best_model_name, results


if __name__ == "__main__":
    # Import feature columns
    from preprocess import FEATURE_COLUMNS
    
    # Preprocess data
    X_train, X_test, y_train, y_test, scaler, encoders = preprocess_data()
    
    # Train and evaluate models
    best_model, best_model_name, all_results = train_and_compare_models(
        X_train, X_test, y_train, y_test,
        feature_columns=FEATURE_COLUMNS,
        save_best=True
    )
    
    print("\nNext step: Run 'streamlit run app.py' to start the dashboard")
