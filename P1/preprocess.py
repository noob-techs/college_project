# -*- coding: utf-8 -*-
"""
==================================================================
STEP 2: DATA PREPROCESSING
==================================================================
This module handles all data preprocessing tasks:
- Handle missing values
- Encode categorical variables
- Normalize numerical features
- Split data into training and testing sets

Run: python preprocess.py
==================================================================
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os

# ====================================================================
# CONFIGURATION
# ====================================================================

# Columns used for training
FEATURE_COLUMNS = [
    "Age", "Gender", "10th_Percentage", "12th_Percentage",
    "Graduation_Percentage", "Stream", "Technical_Skills",
    "Communication_Skills", "Internships", "Projects",
    "Certifications", "Aptitude_Score",
]

TARGET_COLUMN = "Placement_Status"

TEST_SIZE = 0.2
RANDOM_STATE = 42


# ====================================================================
# PREPROCESSING FUNCTIONS
# ====================================================================

def load_dataset(filepath="dataset.csv"):
    """
    Load dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    print(f"[*] Loading dataset from '{filepath}'...")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File '{filepath}' not found!")
    
    df = pd.read_csv(filepath)
    print(f"[✓] Dataset loaded! Shape: {df.shape}")
    
    return df


def handle_missing_values(df):
    """
    Handle missing values in the dataset.
    - Numeric columns: fill with median
    - Categorical columns: fill with mode
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with missing values handled
    """
    print("[*] Handling missing values...")
    
    df = df.copy()
    
    # Get missing value statistics
    missing_counts = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum()
    if missing_counts.sum() > 0:
        print("    Missing values found:")
        print(missing_counts[missing_counts > 0])
    
    # Fill numeric columns with median
    numeric_cols = df[FEATURE_COLUMNS + [TARGET_COLUMN]].select_dtypes(
        include=[np.number]
    ).columns
    
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"    Filled '{col}' with median: {median_val:.2f}")
    
    # Fill categorical columns with mode
    categorical_cols = df[FEATURE_COLUMNS + [TARGET_COLUMN]].select_dtypes(
        include=['object']
    ).columns
    
    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"    Filled '{col}' with mode: {mode_val}")
    
    print("[✓] Missing values handled!")
    return df


def encode_categorical_variables(df, encoders=None, fit=True):
    """
    Encode categorical variables using LabelEncoder.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    encoders : dict or None
        Dictionary of pre-fitted encoders (for prediction time)
    fit : bool
        Whether to fit new encoders (True for training, False for prediction)
    
    Returns:
    --------
    df : pd.DataFrame
        DataFrame with encoded categorical variables
    encoders : dict
        Dictionary of LabelEncoders for categorical columns
    """
    print("[*] Encoding categorical variables...")
    
    df = df.copy()
    
    if encoders is None:
        encoders = {}
    
    categorical_columns = ["Gender", "Stream", TARGET_COLUMN]
    
    for col in categorical_columns:
        if col not in df.columns:
            continue
        
        if fit:
            # Fit new encoder
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            print(f"    Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")
        else:
            # Use pre-fitted encoder
            le = encoders[col]
            df[col] = le.transform(df[col].astype(str))
    
    print("[✓] Categorical variables encoded!")
    return df, encoders


def prepare_features_and_target(df):
    """
    Separate features and target variable.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Preprocessed dataframe
    
    Returns:
    --------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target variable
    """
    print("[*] Separating features and target...")
    
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    
    print(f"    Features shape: {X.shape}")
    print(f"    Target shape: {y.shape}")
    print("[✓] Features and target separated!")
    
    return X, y


def scale_features(X_train, X_test, scaler=None, fit=True):
    """
    Standardize features using StandardScaler.
    
    Parameters:
    -----------
    X_train : pd.DataFrame or np.ndarray
        Training features
    X_test : pd.DataFrame or np.ndarray
        Testing features
    scaler : StandardScaler or None
        Pre-fitted scaler (for prediction time)
    fit : bool
        Whether to fit new scaler
    
    Returns:
    --------
    X_train_scaled : np.ndarray
        Scaled training features
    X_test_scaled : np.ndarray
        Scaled testing features
    scaler : StandardScaler
        Fitted scaler object
    """
    print("[*] Scaling features...")
    
    if scaler is None:
        scaler = StandardScaler()
    
    if fit:
        X_train_scaled = scaler.fit_transform(X_train)
        print("    Scaler fitted on training data")
    else:
        X_train_scaled = scaler.transform(X_train)
    
    X_test_scaled = scaler.transform(X_test)
    
    print(f"    Training features scaled - Mean: {X_train_scaled.mean():.4f}, "
          f"Std: {X_train_scaled.std():.4f}")
    print("[✓] Features scaled!")
    
    return X_train_scaled, X_test_scaled, scaler


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """
    Split data into training and testing sets with stratification.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target variable
    test_size : float
        Proportion of test set
    random_state : int
        Random seed
    
    Returns:
    --------
    X_train, X_test, y_train, y_test : arrays
        Split data
    """
    print(f"[*] Splitting data ({test_size*100:.0f}% test size)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Maintain class distribution
    )
    
    print(f"    Training set: {X_train.shape[0]} samples")
    print(f"    Testing set: {X_test.shape[0]} samples")
    print(f"    Class distribution (train): {(y_train == 1).sum()} placed, "
          f"{(y_train == 0).sum()} not placed")
    print("[✓] Data split completed!")
    
    return X_train, X_test, y_train, y_test


# ====================================================================
# COMPLETE PREPROCESSING PIPELINE
# ====================================================================

def preprocess_data(filepath="dataset.csv", save_objects=True):
    """
    Complete preprocessing pipeline.
    
    Parameters:
    -----------
    filepath : str
        Path to dataset CSV
    save_objects : bool
        Whether to save scaler and encoders to pickle files
    
    Returns:
    --------
    X_train_scaled : np.ndarray
        Scaled training features
    X_test_scaled : np.ndarray
        Scaled testing features
    y_train : np.ndarray
        Training target
    y_test : np.ndarray
        Testing target
    scaler : StandardScaler
        Fitted scaler
    encoders : dict
        Fitted encoders
    """
    
    print("\n" + "="*70)
    print("DATA PREPROCESSING PIPELINE")
    print("="*70 + "\n")
    
    # Step 1: Load dataset
    df = load_dataset(filepath)
    
    # Step 2: Handle missing values
    df = handle_missing_values(df)
    
    # Step 3: Encode categorical variables
    df, encoders = encode_categorical_variables(df, fit=True)
    
    # Step 4: Separate features and target
    X, y = prepare_features_and_target(df)
    
    # Step 5: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Step 6: Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, fit=True)
    
    # Step 7: Save preprocessing objects
    if save_objects:
        print("\n[*] Saving preprocessing objects...")
        
        # Save scaler
        with open("scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)
        print("    Saved scaler to 'scaler.pkl'")
        
        # Save encoders
        with open("encoders.pkl", "wb") as f:
            pickle.dump(encoders, f)
        print("    Saved encoders to 'encoders.pkl'")
        
        # Save feature columns
        with open("feature_columns.pkl", "wb") as f:
            pickle.dump(FEATURE_COLUMNS, f)
        print("    Saved feature columns to 'feature_columns.pkl'")
    
    print("\n" + "="*70)
    print("PREPROCESSING COMPLETE!")
    print("="*70)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, encoders


if __name__ == "__main__":
    # Run preprocessing
    X_train, X_test, y_train, y_test, scaler, encoders = preprocess_data(
        filepath="dataset.csv"
    )
    
    print("\nNext step: Run 'python model.py' to train models")
