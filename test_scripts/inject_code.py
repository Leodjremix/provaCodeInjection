import requests
import time

BACKEND_URL = "http://localhost:8000/api"

# 1. Dataset Code
dataset_code = """
import numpy as np
import pandas as pd

def load_data():
    # Simulate loading data (e.g., medical records for mortality prediction)
    # Features: Age, Blood Pressure, Cholesterol
    # Target: Mortality (0 or 1)
    np.random.seed(42)
    X = np.random.rand(100, 3) * 100
    y = np.random.randint(0, 2, 100)
    df = pd.DataFrame(X, columns=['Age', 'BloodPressure', 'Cholesterol'])
    df['Mortality'] = y
    return df
"""

# 2. Preprocessing Code
preprocessing_code = """
import pandas as pd

def preprocess(df):
    # Calculate additional feature or filter
    # Drop rows with missing values (simulated)
    df = df.dropna()
    X = df[['Age', 'BloodPressure', 'Cholesterol']].values
    y = df['Mortality'].values
    return X, y
"""

# 3. Model Code (XGBoost matching Flower NumPYClient API)
model_code = """
import xgboost as xgb
import numpy as np
from sklearn.metrics import accuracy_score

class DynamicModel:
    def __init__(self):
        self.model = xgb.XGBClassifier(n_estimators=10, max_depth=3, use_label_encoder=False, eval_metric='logloss')
        self.is_fitted = False

    def get_parameters(self, config=None):
        if not self.is_fitted:
            # Return empty params if not fitted, or some initial state
            return []

        # XGBoost doesn't easily expose weights like NNs, but for BYOC demonstration
        # we can extract the booster's raw dump or assume a simplified parameter exchange.
        # Here we mock it for the sake of the dynamic execution demonstration.
        # A real XGBoost federated implementation requires exchanging histograms or trees.
        booster = self.model.get_booster()
        # Mock parameter extraction:
        return [np.array([1.0])]

    def set_parameters(self, parameters):
        if not parameters:
            return
        # Mock parameter setting
        pass

    def fit(self, X, y):
        self.model.fit(X, y)
        self.is_fitted = True
        # Return mocked parameters, number of examples, and metrics
        return self.get_parameters(), len(X), {}

    def evaluate(self, X, y):
        if not self.is_fitted:
            self.model.fit(X, y)
            self.is_fitted = True
        preds = self.model.predict(X)
        acc = accuracy_score(y, preds)
        loss = 1.0 - acc # dummy loss
        return loss, len(X), {"accuracy": acc}
"""

def create_component(endpoint, name, code):
    url = f"{BACKEND_URL}/{endpoint}"
    payload = {"name": name, "code": code}
    response = requests.post(url, json=payload)
    response.raise_for_status()
    print(f"Created {name} in {endpoint}: {response.json()}")
    return response.json()["id"]

def test_injection():
    print("Waiting for backend to be ready...")
    for _ in range(10):
        try:
            requests.get("http://localhost:8000/docs")
            break
        except requests.ConnectionError:
            time.sleep(2)

    print("Creating components...")
    ds_id = create_component("datasets", "Mortality Dataset", dataset_code)
    prep_id = create_component("preprocessing", "Basic Cleaning", preprocessing_code)
    model_id = create_component("models", "XGBoost Mortality", model_code)

    print("Activating experiment...")
    payload = {
        "name": "Test Federated Mortality Prediction",
        "dataset_id": ds_id,
        "preprocessing_id": prep_id,
        "model_id": model_id
    }
    response = requests.post(f"{BACKEND_URL}/experiments", json=payload)
    response.raise_for_status()
    print("Experiment activated:", response.json())

if __name__ == "__main__":
    test_injection()
