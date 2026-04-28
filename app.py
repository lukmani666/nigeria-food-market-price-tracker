"""
Smart Price Tracker for Food Markets (Nigeria)
Production-ready Streamlit Application
"""

import os
import warnings

# Suppress warnings before importing TensorFlow
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Nigeria Food Price Tracker",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Load models and artifacts
@st.cache_resource
def load_models():
    """Load trained models and preprocessing artifacts"""
    try:
        xgb_pipeline = joblib.load('models/xgb_pipeline.pkl')
        label_encoders = joblib.load('models/label_encoders.pkl')
        feature_columns = joblib.load('models/feature_columns.pkl')
        
        # Load LSTM if available (support both .keras and .h5 formats)
        lstm_model = None
        lstm_scaler = None
        try:
            from tensorflow import keras
            try:
                lstm_model = keras.models.load_model('models/lstm_model.keras', compile=False)
            except:
                lstm_model = keras.models.load_model('models/lstm_model.h5', compile=False)
            lstm_scaler = joblib.load('models/lstm_scaler.pkl')
        except Exception as e:
            st.warning(f"LSTM model not available: {e}")
        
        # Load best model name
        try:
            with open('models/best_model.txt', 'r') as f:
                best_model = f.read().strip()
        except:
            best_model = 'XGBoost'
        
        return xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns, best_model
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None, None

# Load dataset
@st.cache_data
def load_data():
    """Load the Nigeria food dataset"""
    try:
        df = pd.read_parquet('data/nigeria_food_dataset.parquet')
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def predict_price(input_data, xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns, model_choice):
    """Make price prediction using selected model"""
    try:
        # Prepare input dataframe
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical features
        for col in label_encoders.keys():
            if col in input_df.columns:
                try:
                    input_df[col] = label_encoders[col].transform([input_data[col]])[0]
                except:
                    # Handle unseen categories
                    input_df[col] = 0
        
        # Ensure all feature columns are present
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        # Reorder columns
        input_df = input_df[feature_columns]
        
        # Make prediction
        if model_choice == 'XGBoost' or lstm_model is None:
            prediction = xgb_pipeline.predict(input_df)[0]
        else:  # LSTM
            input_scaled = lstm_scaler.transform(input_df)
            input_lstm = input_scaled.reshape((1, 1, -1))
            prediction = lstm_model.predict(input_lstm, verbose=0)[0][0]
        
        return max(0, prediction)  # Ensure non-negative price
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

def find_cheapest_markets(df, commodity, admin1=None, top_n=5):
    """Find markets with lowest prices for a commodity"""
    filtered = df[df['commodity'] == commodity].copy()
    
    if admin1:
        filtered = filtered[filtered['admin1'] == admin1]
    
    if len(filtered) == 0:
        return None
    
    # Get latest prices per market
    latest_prices = filtered.sort_values('date').groupby('market').tail(1)
    cheapest = latest_prices.nsmallest(top_n, 'price')[
        ['market', 'admin1', 'admin2', 'price', 'latitude', 'longitude']
    ]
    
    return cheapest

def main():
    # Header
    st.markdown('<div class="main-header">🛒 Smart Price Tracker</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Nigeria Food Market Price Prediction & Analysis</div>', unsafe_allow_html=True)
    
    # Load data and models
    df = load_data()
    xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns, best_model = load_models()
    
    if df is None or xgb_pipeline is None:
        st.error("Failed to load data or models. Please ensure all files are present.")
        return
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", ["Price Prediction", "Market Finder", "Data Explorer", "Model Info"])
    
    # Model selection
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Selection")
    available_models = ['XGBoost']
    if lstm_model is not None:
        available_models.append('LSTM')
    
    model_choice = st.sidebar.selectbox(
        "Choose Model",
        available_models,
        index=available_models.index(best_model) if best_model in available_models else 0
    )
    st.sidebar.info(f"✨ Recommended: {best_model}")
    
    # Page routing
    if page == "Price Prediction":
        price_prediction_page(df, xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns, model_choice)
    elif page == "Market Finder":
        market_finder_page(df)
    elif page == "Data Explorer":
        data_explorer_page(df)
    else:
        model_info_page(best_model)

def price_prediction_page(df, xgb_pipeline, lstm_model, lstm_scaler, label_encoders, feature_columns, model_choice):
    """Price prediction interface"""
    st.header("🎯 Predict Food Prices")
    st.markdown("Enter the details below to get a price prediction")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        admin1 = st.selectbox("State", sorted(df['admin1'].unique()))
        admin2_options = sorted(df[df['admin1'] == admin1]['admin2'].unique())
        admin2 = st.selectbox("Local Government Area (LGA)", admin2_options)
        
        market_options = sorted(df[(df['admin1'] == admin1) & (df['admin2'] == admin2)]['market'].unique())
        market = st.selectbox("Market", market_options)
    
    with col2:
        category = st.selectbox("Category", sorted(df['category'].unique()))
        commodity_options = sorted(df[df['category'] == category]['commodity'].unique())
        commodity = st.selectbox("Commodity", commodity_options)
        
        unit_options = sorted(df[df['commodity'] == commodity]['unit'].unique())
        unit = st.selectbox("Unit", unit_options)
    
    with col3:
        pricetype = st.selectbox("Price Type", sorted(df['pricetype'].unique()))
        
        # Date selection
        selected_date = st.date_input("Date", datetime.now())
        
        # Get coordinates for selected market
        market_data = df[df['market'] == market].iloc[0]
        latitude = market_data['latitude']
        longitude = market_data['longitude']
    
    # Prepare input
    input_data = {
        'admin1': admin1,
        'admin2': admin2,
        'market': market,
        'category': category,
        'commodity': commodity,
        'unit': unit,
        'pricetype': pricetype,
        'latitude': latitude,
        'longitude': longitude,
        'year': selected_date.year,
        'month': selected_date.month,
        'day': selected_date.day,
        'day_of_week': selected_date.weekday(),
        'quarter': (selected_date.month - 1) // 3 + 1
    }
    
    # Predict button
    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        with st.spinner("Calculating prediction..."):
            prediction = predict_price(
                input_data, xgb_pipeline, lstm_model, lstm_scaler,
                label_encoders, feature_columns, model_choice
            )
            
            if prediction is not None:
                st.success("Prediction Complete!")
                
                # Display prediction
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Predicted Price", f"₦{prediction:,.2f}")
                with col2:
                    st.metric("Model Used", model_choice)
                with col3:
                    # Get historical average for comparison
                    hist_avg = df[(df['commodity'] == commodity) & (df['market'] == market)]['price'].mean()
                    diff = ((prediction - hist_avg) / hist_avg * 100) if hist_avg > 0 else 0
                    st.metric("vs Historical Avg", f"{diff:+.1f}%")
                
                # Show similar historical prices
                st.subheader("📊 Historical Context")
                similar = df[
                    (df['commodity'] == commodity) &
                    (df['admin1'] == admin1)
                ].sort_values('date', ascending=False).head(10)
                
                if len(similar) > 0:
                    fig = px.line(
                        similar, x='date', y='price',
                        title=f'Recent Price Trend for {commodity} in {admin1}',
                        labels={'price': 'Price (₦)', 'date': 'Date'}
                    )
                    fig.add_hline(y=prediction, line_dash="dash", line_color="red",
                                annotation_text="Predicted Price")
                    st.plotly_chart(fig, use_container_width=True)

def market_finder_page(df):
    """Market finder interface"""
    st.header("🗺️ Find Cheapest Markets")
    st.markdown("Discover markets with the lowest prices for your desired commodity")
    
    col1, col2 = st.columns(2)
    
    with col1:
        commodity = st.selectbox("Select Commodity", sorted(df['commodity'].unique()), key='mf_commodity')
    
    with col2:
        state_filter = st.selectbox(
            "Filter by State (Optional)",
            ['All States'] + sorted(df['admin1'].unique().tolist()),
            key='mf_state'
        )
    
    top_n = st.slider("Number of markets to show", 5, 20, 10)
    
    if st.button("🔍 Find Markets", type="primary"):
        admin1_filter = None if state_filter == 'All States' else state_filter
        cheapest = find_cheapest_markets(df, commodity, admin1_filter, top_n)
        
        if cheapest is not None and len(cheapest) > 0:
            st.success(f"Found {len(cheapest)} markets with lowest prices!")
            
            # Display table
            st.subheader("📋 Cheapest Markets")
            display_df = cheapest.copy()
            display_df['price'] = display_df['price'].apply(lambda x: f"₦{x:,.2f}")
            display_df = display_df.rename(columns={
                'market': 'Market',
                'admin1': 'State',
                'admin2': 'LGA',
                'price': 'Price'
            })
            st.dataframe(
                display_df[['Market', 'State', 'LGA', 'Price']],
                use_container_width=True,
                hide_index=True
            )
            
            # Map visualization
            st.subheader("🗺️ Market Locations")
            fig = px.scatter_mapbox(
                cheapest,
                lat='latitude',
                lon='longitude',
                hover_name='market',
                hover_data={'price': ':,.2f', 'admin1': True, 'latitude': False, 'longitude': False},
                color='price',
                size='price',
                color_continuous_scale='RdYlGn_r',
                zoom=5,
                height=500
            )
            fig.update_layout(mapbox_style="open-street-map")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data found for the selected commodity and location.")

def data_explorer_page(df):
    """Data exploration interface"""
    st.header("📊 Data Explorer")
    st.markdown("Explore the Nigeria food market dataset")
    
    # Dataset overview
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Commodities", df['commodity'].nunique())
    with col3:
        st.metric("Markets", df['market'].nunique())
    with col4:
        st.metric("States", df['admin1'].nunique())
    
    # Filters
    st.subheader("🔍 Filter Data")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        selected_states = st.multiselect("States", sorted(df['admin1'].unique()))
    with col2:
        selected_commodities = st.multiselect("Commodities", sorted(df['commodity'].unique()))
    with col3:
        date_range = st.date_input("Date Range", [df['date'].min(), df['date'].max()])
    
    # Apply filters
    filtered_df = df.copy()
    if selected_states:
        filtered_df = filtered_df[filtered_df['admin1'].isin(selected_states)]
    if selected_commodities:
        filtered_df = filtered_df[filtered_df['commodity'].isin(selected_commodities)]
    if len(date_range) == 2:
        filtered_df = filtered_df[
            (filtered_df['date'] >= pd.Timestamp(date_range[0])) &
            (filtered_df['date'] <= pd.Timestamp(date_range[1]))
        ]
    
    st.info(f"Showing {len(filtered_df):,} records")
    
    # Visualizations
    tab1, tab2, tab3 = st.tabs(["Price Trends", "Distribution", "Raw Data"])
    
    with tab1:
        if len(filtered_df) > 0:
            # Price trends over time
            trend_data = filtered_df.groupby(['date', 'commodity'])['price'].mean().reset_index()
            fig = px.line(
                trend_data, x='date', y='price', color='commodity',
                title='Average Price Trends Over Time',
                labels={'price': 'Average Price (₦)', 'date': 'Date'}
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        if len(filtered_df) > 0:
            # Price distribution
            fig = px.box(
                filtered_df, x='commodity', y='price',
                title='Price Distribution by Commodity',
                labels={'price': 'Price (₦)', 'commodity': 'Commodity'}
            )
            fig.update_xaxis(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.dataframe(filtered_df.head(100), use_container_width=True)

def model_info_page(best_model):
    """Model information page"""
    st.header("ℹ️ Model Information")
    
    st.markdown("""
    ### About the Models
    
    This application uses state-of-the-art machine learning models to predict food prices in Nigerian markets.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌳 XGBoost Model")
        st.markdown("""
        - **Type**: Gradient Boosting Regressor
        - **Features**: Uses StandardScaler for normalization
        - **Encoding**: LabelEncoder for categorical variables
        - **Pipeline**: Integrated preprocessing and prediction
        - **Strengths**: Fast, accurate, handles non-linear relationships
        """)
    
    with col2:
        st.subheader("🧠 LSTM Model")
        st.markdown("""
        - **Type**: Long Short-Term Memory Neural Network
        - **Architecture**: 2 LSTM layers + Dense layers
        - **Features**: Standardized inputs with dropout regularization
        - **Training**: Early stopping to prevent overfitting
        - **Strengths**: Captures temporal patterns and sequences
        """)
    
    st.markdown("---")
    st.success(f"✨ **Recommended Model**: {best_model}")
    
    # Load and display comparison if available
    try:
        comparison = pd.read_csv('models/model_comparison.csv')
        st.subheader("📊 Model Performance Comparison")
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    except:
        pass
    
    st.markdown("""
    ### Features Used
    
    The models use the following features for prediction:
    
    **Categorical Features:**
    - State (admin1)
    - Local Government Area (admin2)
    - Market name
    - Food category
    - Commodity name
    - Measurement unit
    - Price type
    
    **Numerical Features:**
    - Geographic coordinates (latitude, longitude)
    - Temporal features (year, month, day, day of week, quarter)
    """)

if __name__ == "__main__":
    main()
