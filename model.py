import numpy as np
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV
import joblib

def evaluate_model(true, predicted):
    mae = mean_absolute_error(true, predicted)
    mse = mean_squared_error(true, predicted)
    rmse = np.sqrt(mse)
    r2_square = r2_score(true, predicted)
    return mae, rmse, r2_square

class CarPriceModel:
    def __init__(self):
        self.models = {
            "Linear Regression": LinearRegression(),
            "Lasso": Lasso(),
            "Ridge": Ridge(),
            "K-Neighbors Regressor": KNeighborsRegressor(),
            "Decision Tree": DecisionTreeRegressor(),
            "Random Forest Regressor": RandomForestRegressor(),
            "Adaboost Regressor": AdaBoostRegressor(),
            "Gradient Boost Regressor": GradientBoostingRegressor(),
            "Xgboost Regressor": XGBRegressor()
        }
        self.best_models = {}
        self.hyperparams = {
            "RF": {
                "max_depth": [5, 8, 15, None, 10],
                "max_features": [5, 7, "auto", 8],
                "min_samples_split": [2, 8, 15, 20],
                "n_estimators": [100, 200, 500, 1000]
            },
            "XGboost": {
                "learning_rate": [0.1, 0.01],
                "max_depth": [5, 8, 12, 20, 30],
                "n_estimators": [100, 200, 300],
                "colsample_bytree": [0.5, 0.8, 1, 0.3, 0.4]
            }
        }

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        results = {}
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            train_mae, train_rmse, train_r2 = evaluate_model(y_train, y_train_pred)
            test_mae, test_rmse, test_r2 = evaluate_model(y_test, y_test_pred)

            results[name] = {
                "train": {"mae": train_mae, "rmse": train_rmse, "r2": train_r2},
                "test": {"mae": test_mae, "rmse": test_rmse, "r2": test_r2}
            }

            print(f"{name}")
            print(f"Train - RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R2: {train_r2:.4f}")
            print(f"Test - RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R2: {test_r2:.4f}")
            print("="*35)

        return results

    def hyperparameter_tuning(self, X_train, y_train):
        tuned_models = [
            ("RF", RandomForestRegressor(), self.hyperparams["RF"]),
            ("XGboost", XGBRegressor(), self.hyperparams["XGboost"])
        ]

        best_params = {}
        for name, model, params in tuned_models:
            random_search = RandomizedSearchCV(
                estimator=model,
                param_distributions=params,
                n_iter=100,
                cv=3,
                verbose=2,
                n_jobs=-1
            )
            random_search.fit(X_train, y_train)
            best_params[name] = random_search.best_params_
            print(f"Best params for {name}: {random_search.best_params_}")

        self.best_models = {
            "Random Forest Regressor": RandomForestRegressor(**best_params["RF"], n_jobs=-1),
            "Xgboost Regressor": XGBRegressor(**best_params["XGboost"])
        }

        return self.best_models

    def train_best_models(self, X_train, X_test, y_train, y_test):
        results = {}
        for name, model in self.best_models.items():
            model.fit(X_train, y_train)
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            train_mae, train_rmse, train_r2 = evaluate_model(y_train, y_train_pred)
            test_mae, test_rmse, test_r2 = evaluate_model(y_test, y_test_pred)

            results[name] = {
                "train": {"mae": train_mae, "rmse": train_rmse, "r2": train_r2},
                "test": {"mae": test_mae, "rmse": test_rmse, "r2": test_r2}
            }

            print(f"{name}")
            print(f"Train - RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}, R2: {train_r2:.4f}")
            print(f"Test - RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R2: {test_r2:.4f}")
            print("="*35)

        return results

    def save_model(self, model, filename):
        joblib.dump(model, filename)

    def load_model(self, filename):
        return joblib.load(filename)
