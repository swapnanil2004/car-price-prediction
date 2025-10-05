import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

class CarPriceData:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.preprocessor = None

    def load_data(self):
        self.df = pd.read_csv(self.data_path, index_col=0)
        # Drop unnecessary columns
        self.df.drop(['car_name', 'brand'], axis=1, inplace=True)
        self.y = self.df['selling_price']
        self.X = self.df.drop(['selling_price'], axis=1)

    def preprocess(self):
        # Encode 'model' column
        le = LabelEncoder()
        self.X['model'] = le.fit_transform(self.X['model'])

        # Identify numerical and categorical features
        num_features = self.X.select_dtypes(exclude="object").columns.tolist()
        onehot_columns = ['seller_type', 'fuel_type', 'transmission_type']

        # Define transformers
        numeric_transformer = StandardScaler()
        oh_transformer = OneHotEncoder(drop='first')

        # Create column transformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("onehot", oh_transformer, onehot_columns),
                ("scaler", numeric_transformer, num_features)
            ],
            remainder='passthrough'
        )

        # Fit and transform features
        self.X = self.preprocessor.fit_transform(self.X)

    def get_features_and_target(self):
        return self.X, self.y

    def get_preprocessor(self):
        return self.preprocessor
