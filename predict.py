import pandas as pd
import numpy as np
from data import CarPriceData
from model import CarPriceModel
import joblib

class CarPricePredictor:
    def __init__(self, model_path, preprocessor_path):
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)

    def predict(self, input_data):
        """
        Predict car price based on input features.
        input_data should be a dictionary with keys: model, seller_type, fuel_type, transmission_type, vehicle_age, km_driven, mileage, engine, max_power, seats
        """
        # Convert input to DataFrame
        df = pd.DataFrame([input_data])

        # Preprocess the input
        # Note: We need to handle encoding for 'model' and one-hot encoding for categorical features
        # For simplicity, assume the input has 'model' as string and we need to encode it
        # In a real scenario, you'd need the label encoder for 'model'
        # Here, we'll assume 'model' is already encoded or handle it accordingly

        # For now, let's assume input has 'model' as encoded value
        # Apply preprocessing
        processed_data = self.preprocessor.transform(df)

        # Make prediction
        prediction = self.model.predict(processed_data)
        return prediction[0]

# Example usage
if __name__ == "__main__":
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
