"""
Quick script to run model training without Jupyter
Useful for production environments or automated training
"""

import os
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# Import TensorFlow with logging suppressed
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib


def print_header():
    """Print training script header"""
    print("=" * 60)
    print("Smart Price Tracker - Model Training")
    print("=" * 60)


def create_models_directory():
    """Create models directory if it doesn't exist"""
    os.makedirs('models', exist_ok=True)


def load_dataset(file_path='data/nigeria_food_dataset.parquet'):
    """
    Load the Nigeria food dataset from parquet file
    
    Args:
        file_path (str): Path to the parquet file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    print("\n[1/8] Loading dataset...")
    df = pd.read_parquet(file_path)
    print(f"✓ Loaded {len(df):,} records with {len(df.columns)} columns")
    return df


def engineer_features(df):
    """
    Perform feature engineering on the dataset
    
    Args:
        df (pd.DataFrame): Input dataset
        
    Returns:
        tuple: (processed_data, categorical_features, numerical_features, target)
    """
    print("\n[2/8] Engineering features...")
    data = df.copy()
    
    # Extract date features
    data['year'] = data['date'].dt.year
    data['month'] = data['date'].dt.month
    data['day'] = data['date'].dt.day
    data['day_of_week'] = data['date'].dt.dayofweek
    data['quarter'] = data['date'].dt.quarter
    
    # Define feature groups
    categorical_features = ['admin1', 'admin2', 'market', 'category', 'commodity', 'unit', 'pricetype']
    numerical_features = ['latitude', 'longitude', 'year', 'month', 'day', 'day_of_week', 'quarter']
    target = 'price'
    
    print(f"✓ Created {len(numerical_features)} numerical features")
    
    return data, categorical_features, numerical_features, target


def encode_categorical_features(data, categorical_features):
    """
    Encode categorical features using LabelEncoder
    
    Args:
        data (pd.DataFrame): Dataset with categorical features
        categorical_features (list): List of categorical feature names
        
    Returns:
        tuple: (encoded_data, label_encoders_dict)
    """
    print("\n[3/8] Encoding categorical variables...")
    label_encoders = {}
    data_encoded = data.copy()
    
    for col in categorical_features:
        le = LabelEncoder()
        data_encoded[col] = le.fit_transform(data[col].astype(str))
        label_encoders[col] = le
    
    print(f"✓ Encoded {len(categorical_features)} categorical features")
    
    return data_encoded, label_encoders


def prepare_train_test_split(data_encoded, categorical_features, numerical_features, target, test_size=0.2, random_state=42):
    """
    Prepare features and split into train/test sets
    
    Args:
        data_encoded (pd.DataFrame): Encoded dataset
        categorical_features (list): List of categorical feature names
        numerical_features (list): List of numerical feature names
        target (str): Target variable name
        test_size (float): Proportion of test set
        random_state (int): Random seed
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_columns)
    """
    print("\n[4/8] Preparing train/test split...")
    
    feature_columns = categorical_features + numerical_features
    X = data_encoded[feature_columns]
    y = data_encoded[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    print(f"✓ Training set: {X_train.shape[0]:,} samples")
    print(f"✓ Test set: {X_test.shape[0]:,} samples")
    
    return X_train, X_test, y_train, y_test, feature_columns


def train_xgboost_model(X_train, y_train, X_test, y_test):
    """
    Train XGBoost model with StandardScaler pipeline
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        X_test (pd.DataFrame): Test features
        y_test (pd.Series): Test target
        
    Returns:
        tuple: (xgb_pipeline, y_pred_xgb, xgb_mae, xgb_rmse, xgb_r2)
    """
    print("\n[5/8] Training XGBoost model...")
    
    xgb_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb', xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=7,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        ))
    ])
    
    xgb_pipeline.fit(X_train, y_train)
    y_pred_xgb = xgb_pipeline.predict(X_test)
    
    # Calculate metrics
    xgb_mae = mean_absolute_error(y_test, y_pred_xgb)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    xgb_r2 = r2_score(y_test, y_pred_xgb)
    
    print(f"✓ XGBoost trained - MAE: ₦{xgb_mae:.2f}, RMSE: ₦{xgb_rmse:.2f}, R²: {xgb_r2:.4f}")
    
    return xgb_pipeline, y_pred_xgb, xgb_mae, xgb_rmse, xgb_r2


def train_lstm_model(X_train, y_train, X_test, y_test):
    """
    Train LSTM neural network model
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        X_test (pd.DataFrame): Test features
        y_test (pd.Series): Test target
        
    Returns:
        tuple: (lstm_model, scaler_lstm, y_pred_lstm, lstm_mae, lstm_rmse, lstm_r2)
    """
    print("\n[6/8] Training LSTM model...")
    
    # Scale data
    scaler_lstm = StandardScaler()
    X_train_scaled = scaler_lstm.fit_transform(X_train)
    X_test_scaled = scaler_lstm.transform(X_test)
    
    # Reshape for LSTM (samples, timesteps, features)
    X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
    X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))
    
    # Build LSTM model
    lstm_model = Sequential([
        LSTM(128, activation='relu', return_sequences=True, input_shape=(1, X_train_scaled.shape[1])),
        Dropout(0.2),
        LSTM(64, activation='relu', return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    
    # Compile without metrics to avoid serialization issues
    lstm_model.compile(optimizer='adam', loss='mse')
    
    # Train with early stopping
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)
    
    history = lstm_model.fit(
        X_train_lstm, y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=64,
        callbacks=[early_stop],
        verbose=0
    )
    
    # Predict and evaluate
    y_pred_lstm = lstm_model.predict(X_test_lstm, verbose=0).flatten()
    
    lstm_mae = mean_absolute_error(y_test, y_pred_lstm)
    lstm_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lstm))
    lstm_r2 = r2_score(y_test, y_pred_lstm)
    
    print(f"✓ LSTM trained - MAE: ₦{lstm_mae:.2f}, RMSE: ₦{lstm_rmse:.2f}, R²: {lstm_r2:.4f}")
    
    return lstm_model, scaler_lstm, y_pred_lstm, lstm_mae, lstm_rmse, lstm_r2


def compare_models(xgb_mae, xgb_rmse, xgb_r2, lstm_mae, lstm_rmse, lstm_r2):
    """
    Compare model performance and determine best model
    
    Args:
        xgb_mae (float): XGBoost MAE
        xgb_rmse (float): XGBoost RMSE
        xgb_r2 (float): XGBoost R² score
        lstm_mae (float): LSTM MAE
        lstm_rmse (float): LSTM RMSE
        lstm_r2 (float): LSTM R² score
        
    Returns:
        tuple: (comparison_df, best_model_name)
    """
    print("\n[7/8] Comparing models...")
    
    comparison_df = pd.DataFrame({
        'Model': ['XGBoost', 'LSTM'],
        'MAE': [xgb_mae, lstm_mae],
        'RMSE': [xgb_rmse, lstm_rmse],
        'R² Score': [xgb_r2, lstm_r2]
    })
    
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(comparison_df.to_string(index=False))
    print("=" * 60)
    
    best_model_name = comparison_df.loc[comparison_df['R² Score'].idxmax(), 'Model']
    print(f"\n🏆 Best Model: {best_model_name}")
    
    return comparison_df, best_model_name


def save_models_and_artifacts(xgb_pipeline, lstm_model, scaler_lstm, label_encoders, 
                               feature_columns, comparison_df, best_model_name):
    """
    Save all trained models and artifacts
    
    Args:
        xgb_pipeline: Trained XGBoost pipeline
        lstm_model: Trained LSTM model
        scaler_lstm: LSTM scaler
        label_encoders (dict): Dictionary of label encoders
        feature_columns (list): List of feature column names
        comparison_df (pd.DataFrame): Model comparison dataframe
        best_model_name (str): Name of best performing model
    """
    print("\n[8/8] Saving models and artifacts...")
    
    # Save XGBoost
    joblib.dump(xgb_pipeline, 'models/xgb_pipeline.pkl')
    print("✓ XGBoost pipeline saved")
    
    # Save LSTM with recommended format
    lstm_model.save('models/lstm_model.keras')
    print("✓ LSTM model saved")
    
    # Save LSTM scaler
    joblib.dump(scaler_lstm, 'models/lstm_scaler.pkl')
    print("✓ LSTM scaler saved")
    
    # Save label encoders
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    print("✓ Label encoders saved")
    
    # Save feature columns
    joblib.dump(feature_columns, 'models/feature_columns.pkl')
    print("✓ Feature columns saved")
    
    # Save comparison
    comparison_df.to_csv('models/model_comparison.csv', index=False)
    print("✓ Model comparison saved")
    
    # Save best model name
    with open('models/best_model.txt', 'w') as f:
        f.write(best_model_name)
    print(f"✓ Best model ({best_model_name}) saved")


def create_visualizations(comparison_df, xgb_pipeline, feature_columns):
    """
    Create and save visualization charts
    
    Args:
        comparison_df (pd.DataFrame): Model comparison dataframe
        xgb_pipeline: Trained XGBoost pipeline
        feature_columns (list): List of feature column names
    """
    print("\n[Bonus] Creating visualizations...")
    
    try:
        # Model comparison chart
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        metrics = ['MAE', 'RMSE', 'R² Score']
        
        for idx, metric in enumerate(metrics):
            axes[idx].bar(comparison_df['Model'], comparison_df[metric], color=['#1f77b4', '#ff7f0e'])
            axes[idx].set_title(f'{metric} Comparison')
            axes[idx].set_ylabel(metric)
            axes[idx].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('models/model_comparison.png', dpi=150, bbox_inches='tight')
        print("✓ Comparison chart saved")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': xgb_pipeline.named_steps['xgb'].feature_importances_
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(10, 6))
        plt.barh(feature_importance['feature'][:15], feature_importance['importance'][:15])
        plt.xlabel('Importance')
        plt.title('Top 15 Feature Importance (XGBoost)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('models/feature_importance.png', dpi=150, bbox_inches='tight')
        print("✓ Feature importance chart saved")
        
    except Exception as e:
        print(f"⚠ Visualization error (non-critical): {e}")


def print_completion_message():
    """Print training completion message"""
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Review model performance in models/model_comparison.csv")
    print("2. Run the Streamlit app: streamlit run app.py")
    print("=" * 60)


def main():
    """Main training pipeline"""
    # Print header
    print_header()
    
    # Create models directory
    create_models_directory()
    
    # Load dataset
    df = load_dataset()
    
    # Engineer features
    data, categorical_features, numerical_features, target = engineer_features(df)
    
    # Encode categorical features
    data_encoded, label_encoders = encode_categorical_features(data, categorical_features)
    
    # Prepare train/test split
    X_train, X_test, y_train, y_test, feature_columns = prepare_train_test_split(
        data_encoded, categorical_features, numerical_features, target
    )
    
    # Train XGBoost
    xgb_pipeline, y_pred_xgb, xgb_mae, xgb_rmse, xgb_r2 = train_xgboost_model(
        X_train, y_train, X_test, y_test
    )
    
    # Train LSTM
    lstm_model, scaler_lstm, y_pred_lstm, lstm_mae, lstm_rmse, lstm_r2 = train_lstm_model(
        X_train, y_train, X_test, y_test
    )
    
    # Compare models
    comparison_df, best_model_name = compare_models(
        xgb_mae, xgb_rmse, xgb_r2, lstm_mae, lstm_rmse, lstm_r2
    )
    
    # Save models and artifacts
    save_models_and_artifacts(
        xgb_pipeline, lstm_model, scaler_lstm, label_encoders,
        feature_columns, comparison_df, best_model_name
    )
    
    # Create visualizations
    create_visualizations(comparison_df, xgb_pipeline, feature_columns)
    
    # Print completion message
    print_completion_message()


if __name__ == "__main__":
    main()
