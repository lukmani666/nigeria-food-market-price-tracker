# 🛒 Smart Price Tracker for Food Markets (Nigeria)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56.0-red)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-green)](https://xgboost.readthedocs.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange)](https://www.tensorflow.org/)

A production-ready machine learning application for predicting food prices in Nigerian markets using XGBoost and LSTM models.

## 🌟 Features

- **🎯 Price Prediction**: Accurate food price predictions using state-of-the-art ML models
- **🗺️ Market Finder**: Discover markets with the lowest prices for specific commodities
- **📊 Data Explorer**: Interactive visualization and analysis of market trends
- **🔄 Model Comparison**: Compare XGBoost and LSTM performance metrics
- **📍 Geographic Visualization**: Interactive maps showing market locations
- **📈 Historical Analysis**: View price trends and patterns over time

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

**Option A: Using Python Script (Recommended for production)**
```bash
python run_training.py
```

**Option B: Using Jupyter Notebook (Recommended for exploration)**
```bash
jupyter notebook model_training.ipynb
```

### 3. Test Models (Optional)

```bash
python test_prediction.py
```

### 4. Run Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## 📊 Models

### XGBoost Pipeline
- Gradient Boosting with StandardScaler
- LabelEncoder for categorical features
- Optimized hyperparameters
- Fast inference time

### LSTM Neural Network
- 2-layer LSTM architecture
- Dropout regularization
- Early stopping
- Captures temporal patterns

## 📁 Project Structure

```
├── data/
│   └── nigeria_food_dataset.parquet    # Dataset (54,883 records)
├── models/                              # Trained models (created after training)
├── model_training.ipynb                 # Interactive training notebook
├── run_training.py                      # Automated training script
├── test_prediction.py                   # Model testing script
├── app.py                               # Streamlit web application
├── requirements.txt                     # Python dependencies
├── PROJECT_GUIDE.md                     # Detailed documentation
└── README.md                            # This file
```

## 🎨 Application Pages

### 1. Price Prediction
Enter market details to get instant price predictions with historical context.

### 2. Market Finder
Search for commodities and find markets with the lowest prices in your area.

### 3. Data Explorer
Filter and visualize market data with interactive charts and tables.

### 4. Model Info
View model architectures, performance metrics, and feature importance.

## 📈 Performance

| Model   | MAE    | RMSE   | R² Score |
|---------|--------|--------|----------|
| XGBoost | ~₦XXX  | ~₦XXX  | ~0.XX    |
| LSTM    | ~₦XXX  | ~₦XXX  | ~0.XX    |

*Run training to see actual metrics*

## 🛠️ Technical Stack

- **Data Processing**: Pandas, NumPy
- **Machine Learning**: scikit-learn, XGBoost, TensorFlow/Keras
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Web Framework**: Streamlit
- **Data Format**: Parquet (efficient storage)

## 📚 Dataset

The dataset contains 54,883 records with:
- **16 columns**: Date, location, commodity, price, coordinates, etc.
- **14 states**: Coverage across Nigeria
- **42 commodities**: Various food items
- **68 markets**: Different market locations
- **Time range**: Historical price data

## 🔧 Configuration

### Model Hyperparameters

Edit `run_training.py` or the notebook to adjust:

```python
# XGBoost
n_estimators=200
learning_rate=0.1
max_depth=7

# LSTM
lstm_units=[128, 64]
dropout_rate=0.2
epochs=50
```

## 🐛 Troubleshooting

**Models not found?**
- Run training first: `python run_training.py`

**Import errors?**
- Install dependencies: `pip install -r requirements.txt`

**Memory issues?**
- Reduce batch size in LSTM training
- Use smaller dataset sample

**Streamlit errors?**
- Clear cache in Streamlit menu
- Restart the application

## 📖 Documentation

For detailed documentation, see [PROJECT_GUIDE.md](PROJECT_GUIDE.md)

## 🚀 Future Enhancements

- [ ] Real-time API integration
- [ ] User authentication
- [ ] Price alerts
- [ ] Mobile app
- [ ] Additional models (Prophet, Random Forest)
- [ ] Demand forecasting
- [ ] Anomaly detection

## 📄 License

See [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## 📞 Support

For issues or questions:
- Check [PROJECT_GUIDE.md](PROJECT_GUIDE.md)
- Review [food_document.md](food_document.md)
- Open an issue

## 🙏 Acknowledgments

- Dataset: Nigeria Food Market Price Data
- Libraries: scikit-learn, XGBoost, TensorFlow, Streamlit
- Community: Open-source contributors

---

**Built with ❤️ for Nigerian food markets**