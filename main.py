import os
from sklearn.model_selection import train_test_split
from data import CarPriceData
from model import CarPriceModel
import joblib

def main():
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)

    # Load and preprocess data
    data_path = "/Users/swapnanildas/Desktop/ML/RANDOMFOREST/cardekho_imputated.csv"
    data = CarPriceData(data_path)
    data.load_data()
    data.preprocess()
    X, y = data.get_features_and_target()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize model trainer
    model_trainer = CarPriceModel()

    # Train and evaluate all models
    print("Training and evaluating all models...")
    results = model_trainer.train_and_evaluate(X_train, X_test, y_train, y_test)

    # Hyperparameter tuning
    print("\nPerforming hyperparameter tuning...")
    best_models = model_trainer.hyperparameter_tuning(X_train, y_train)

    # Train best models
    print("\nTraining best models with tuned parameters...")
    best_results = model_trainer.train_best_models(X_train, X_test, y_train, y_test)

    # Save the best model (assuming XGBoost performed best, or choose based on results)
    # For simplicity, save the XGBoost model
    best_model = best_models["Xgboost Regressor"]
    model_trainer.save_model(best_model, "models/best_model.pkl")
    model_trainer.save_model(data.get_preprocessor(), "models/preprocessor.pkl")

    print("\nBest model and preprocessor saved to models/ directory.")

if __name__ == "__main__":
    main()
