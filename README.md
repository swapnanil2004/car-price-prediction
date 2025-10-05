# Car Price Prediction Project

This project predicts the selling price of used cars based on various features such as model, seller type, fuel type, transmission type, vehicle age, km driven, mileage, engine, max power, and seats.

## Features

- Data preprocessing with encoding and scaling
- Training multiple machine learning models (Linear Regression, Lasso, Ridge, KNN, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost)
- Hyperparameter tuning for Random Forest and XGBoost
- Model evaluation with RMSE, MAE, and R2 score
- Prediction interface for new car data

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/yourusername/carprice_prediction.git
   cd carprice_prediction
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

### Training the Model

Run the main script to train models and save the best one:
```
python main.py
```

This will:
- Load and preprocess the data
- Train and evaluate multiple models
- Perform hyperparameter tuning
- Save the best model and preprocessor to the `models/` directory

### Making Predictions

Use the prediction script to predict prices for new cars:
```python
from predict import CarPricePredictor

predictor = CarPricePredictor("models/best_model.pkl", "models/preprocessor.pkl")
sample_input = {
    "model": 0,  # Encoded model value
    "seller_type": "Dealer",
    "fuel_type": "Petrol",
    "transmission_type": "Manual",
    "vehicle_age": 5,
    "km_driven": 50000,
    "mileage": 20.0,
    "engine": 1200,
    "max_power": 80.0,
    "seats": 5
}
price = predictor.predict(sample_input)
print(f"Predicted price: {price}")
```

## Project Structure

```
carprice_project/
├── data.py              # Data loading and preprocessing
├── model.py             # Model training and evaluation
├── predict.py           # Prediction interface
├── main.py              # Main script for training
├── requirements.txt     # Python dependencies
├── .gitignore           # Git ignore file
└── README.md            # This file
```

## Data

The project uses the Cardekho dataset (cardekho_imputated.csv) which should be placed in the appropriate path as specified in `main.py`.

## Models

The best performing model (XGBoost with tuned hyperparameters) is saved as `models/best_model.pkl`, and the preprocessor is saved as `models/preprocessor.pkl`.

## Contributing

Feel free to fork the repository and submit pull requests.

## License

This project is open source and available under the [MIT License](LICENSE).
