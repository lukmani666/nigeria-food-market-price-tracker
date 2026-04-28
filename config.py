"""
Configuration file for the Smart Price Tracker application
Modify these settings to customize the application behavior
"""

# Model Configuration
MODEL_CONFIG = {
    'xgboost': {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 7,
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
    },
    'lstm': {
        'units_layer1': 128,
        'units_layer2': 64,
        'dropout_rate': 0.2,
        'dense_units': 32,
        'epochs': 50,
        'batch_size': 64,
        'validation_split': 0.2,
        'early_stopping_patience': 10,
    }
}

# Data Configuration
DATA_CONFIG = {
    'dataset_path': 'data/nigeria_food_dataset.parquet',
    'test_size': 0.2,
    'random_state': 42,
}

# Feature Configuration
FEATURE_CONFIG = {
    'categorical_features': [
        'admin1', 'admin2', 'market', 'category',
        'commodity', 'unit', 'pricetype'
    ],
    'numerical_features': [
        'latitude', 'longitude', 'year', 'month',
        'day', 'day_of_week', 'quarter'
    ],
    'target': 'price',
}

# Model Paths
MODEL_PATHS = {
    'xgb_pipeline': 'models/xgb_pipeline.pkl',
    'lstm_model': 'models/lstm_model.h5',
    'lstm_scaler': 'models/lstm_scaler.pkl',
    'label_encoders': 'models/label_encoders.pkl',
    'feature_columns': 'models/feature_columns.pkl',
    'model_comparison': 'models/model_comparison.csv',
    'best_model': 'models/best_model.txt',
}

# Streamlit Configuration
STREAMLIT_CONFIG = {
    'page_title': 'Nigeria Food Price Tracker',
    'page_icon': '🛒',
    'layout': 'wide',
    'initial_sidebar_state': 'expanded',
}

# Visualization Configuration
VIZ_CONFIG = {
    'color_scheme': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'],
    'map_style': 'open-street-map',
    'default_zoom': 5,
    'chart_height': 500,
}

# Application Settings
APP_SETTINGS = {
    'default_top_markets': 10,
    'max_top_markets': 20,
    'min_top_markets': 5,
    'cache_ttl': 3600,  # seconds
}
