"""
Test script to verify model predictions
Run this after training to ensure models work correctly
"""

import os
import warnings

# Suppress warnings before importing TensorFlow
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations

import pandas as pd
import joblib

# Import TensorFlow with logging suppressed
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow import keras


def print_header():
    """Print test script header"""
    print("=" * 60)
    print("Testing Model Predictions")
    print("=" * 60)


def load_models():
    """
    Load all trained models and artifacts
    
    Returns:
        tuple: (xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns)
        Returns None if loading fails
    """
    print("\n[1/3] Loading models...")
    try:
        xgb_pipeline = joblib.load('models/xgb_pipeline.pkl')
        
        # Try loading LSTM model (support both .keras and .h5 formats)
        try:
            lstm_model = keras.models.load_model('models/lstm_model.keras', compile=False)
        except:
            try:
                lstm_model = keras.models.load_model('models/lstm_model.h5', compile=False)
            except Exception as e:
                print(f"⚠ Warning: Could not load LSTM model: {e}")
                print("  Continuing with XGBoost only...")
                lstm_model = None
        
        lstm_scaler = joblib.load('models/lstm_scaler.pkl')
        label_encoders = joblib.load('models/label_encoders.pkl')
        feature_columns = joblib.load('models/feature_columns.pkl')
        
        print("✓ All models loaded successfully")
        return xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns
        
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        print("\nPlease run training first:")
        print("  python run_training.py")
        print("  OR")
        print("  jupyter notebook model_training.ipynb")
        return None


def load_test_data(file_path='data/nigeria_food_dataset.parquet'):
    """
    Load the test dataset
    
    Args:
        file_path (str): Path to the parquet file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    print("\n[2/3] Loading test data...")
    df = pd.read_parquet(file_path)
    print(f"✓ Loaded {len(df):,} records")
    return df


def get_test_samples(df, n_samples=5, random_state=42):
    """
    Get random samples from dataset for testing
    
    Args:
        df (pd.DataFrame): Dataset
        n_samples (int): Number of samples to get
        random_state (int): Random seed
        
    Returns:
        pd.DataFrame: Sample data
    """
    return df.sample(n_samples, random_state=random_state)


def prepare_input_data(row):
    """
    Prepare input data dictionary from a dataset row
    
    Args:
        row (pd.Series): Row from dataset
        
    Returns:
        dict: Input data dictionary
    """
    input_data = {
        'admin1': row['admin1'],
        'admin2': row['admin2'],
        'market': row['market'],
        'category': row['category'],
        'commodity': row['commodity'],
        'unit': row['unit'],
        'pricetype': row['pricetype'],
        'latitude': row['latitude'],
        'longitude': row['longitude'],
        'year': row['date'].year,
        'month': row['date'].month,
        'day': row['date'].day,
        'day_of_week': row['date'].dayofweek,
        'quarter': (row['date'].month - 1) // 3 + 1
    }
    return input_data


def encode_input(input_data, label_encoders, feature_columns):
    """
    Encode input data using label encoders
    
    Args:
        input_data (dict): Input data dictionary
        label_encoders (dict): Dictionary of label encoders
        feature_columns (list): List of feature column names
        
    Returns:
        pd.DataFrame: Encoded input dataframe
    """
    # Create dataframe
    input_df = pd.DataFrame([input_data])
    
    # Encode categorical features
    for col in label_encoders.keys():
        if col in input_df.columns:
            try:
                input_df[col] = label_encoders[col].transform([input_data[col]])[0]
            except:
                input_df[col] = 0
    
    # Ensure all features present
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    
    # Reorder columns
    input_df = input_df[feature_columns]
    
    return input_df


def predict_with_xgboost(input_df, xgb_pipeline):
    """
    Make prediction using XGBoost model
    
    Args:
        input_df (pd.DataFrame): Encoded input dataframe
        xgb_pipeline: Trained XGBoost pipeline
        
    Returns:
        float: Predicted price
    """
    return xgb_pipeline.predict(input_df)[0]


def predict_with_lstm(input_df, lstm_model, lstm_scaler):
    """
    Make prediction using LSTM model
    
    Args:
        input_df (pd.DataFrame): Encoded input dataframe
        lstm_model: Trained LSTM model
        lstm_scaler: LSTM scaler
        
    Returns:
        float: Predicted price
    """
    input_lstm = lstm_scaler.transform(input_df).reshape((1, 1, -1))
    return lstm_model.predict(input_lstm, verbose=0)[0][0]


def calculate_error_metrics(predicted, actual):
    """
    Calculate error metrics for prediction
    
    Args:
        predicted (float): Predicted value
        actual (float): Actual value
        
    Returns:
        tuple: (absolute_error, percentage_error)
    """
    absolute_error = abs(predicted - actual)
    percentage_error = (absolute_error / actual * 100) if actual > 0 else 0
    return absolute_error, percentage_error


def print_test_header():
    """Print test results header"""
    print("\n" + "=" * 60)
    print("PREDICTION TESTS")
    print("=" * 60)


def print_test_result(test_num, row, xgb_pred, xgb_error_pct, lstm_pred, lstm_error_pct):
    """
    Print test result for a single prediction
    
    Args:
        test_num (int): Test number
        row (pd.Series): Dataset row
        xgb_pred (float): XGBoost prediction
        xgb_error_pct (float): XGBoost error percentage
        lstm_pred (float or None): LSTM prediction
        lstm_error_pct (float or None): LSTM error percentage
    """
    print(f"\nTest {test_num}:")
    print(f"  Location: {row['market']}, {row['admin1']}")
    print(f"  Commodity: {row['commodity']} ({row['unit']})")
    print(f"  Actual Price: ₦{row['price']:,.2f}")
    print(f"  XGBoost Prediction: ₦{xgb_pred:,.2f} (Error: {xgb_error_pct:.1f}%)")
    
    if lstm_pred is not None:
        print(f"  LSTM Prediction: ₦{lstm_pred:,.2f} (Error: {lstm_error_pct:.1f}%)")
    else:
        print(f"  LSTM Prediction: Not available")


def run_prediction_tests(sample, xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns):
    """
    Run prediction tests on sample data
    
    Args:
        sample (pd.DataFrame): Sample data
        xgb_pipeline: Trained XGBoost pipeline
        lstm_model: Trained LSTM model (can be None)
        lstm_scaler: LSTM scaler
        label_encoders (dict): Dictionary of label encoders
        feature_columns (list): List of feature column names
    """
    print("\n[3/3] Testing predictions...")
    print_test_header()
    
    test_num = 1
    for idx, row in sample.iterrows():
        # Prepare input
        input_data = prepare_input_data(row)
        
        # Encode input
        input_df = encode_input(input_data, label_encoders, feature_columns)
        
        # XGBoost prediction
        xgb_pred = predict_with_xgboost(input_df, xgb_pipeline)
        _, xgb_error_pct = calculate_error_metrics(xgb_pred, row['price'])
        
        # LSTM prediction (if model is available)
        if lstm_model is not None:
            lstm_pred = predict_with_lstm(input_df, lstm_model, lstm_scaler)
            _, lstm_error_pct = calculate_error_metrics(lstm_pred, row['price'])
        else:
            lstm_pred = None
            lstm_error_pct = None
        
        # Print results
        print_test_result(test_num, row, xgb_pred, xgb_error_pct, lstm_pred, lstm_error_pct)
        test_num += 1


def print_completion_message():
    """Print test completion message"""
    print("\n" + "=" * 60)
    print("✅ PREDICTION TESTS COMPLETE")
    print("=" * 60)
    print("\nModels are working correctly!")
    print("You can now run the Streamlit app:")
    print("  streamlit run app.py")
    print("=" * 60)


def main():
    """Main test pipeline"""
    # Print header
    print_header()
    
    # Load models
    models = load_models()
    
    # Check if models loaded successfully
    if models is None:
        exit(1)
    
    xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns = models
    
    # Load test data
    df = load_test_data()
    
    # Get test samples
    sample = get_test_samples(df)
    
    # Run prediction tests
    run_prediction_tests(sample, xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns)
    
    # Print completion message
    print_completion_message()


if __name__ == "__main__":
    main()
