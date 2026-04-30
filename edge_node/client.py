import time
import requests
import flwr as fl
import logging

logging.basicConfig(level=logging.INFO)

import os

BACKEND_URL = os.environ.get("BACKEND_URL", "http://backend:8000/api/current_experiment")
FLOWER_SERVER_URL = os.environ.get("FLOWER_SERVER_URL", "flower_server:8080")

def get_current_experiment():
    try:
        response = requests.get(BACKEND_URL)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        logging.error(f"Error fetching experiment: {e}")
        return None

def main():
    last_experiment_id = None

    while True:
        logging.info("Polling backend for active experiment...")
        experiment_payload = get_current_experiment()

        if experiment_payload and experiment_payload.get("experiment_id") != last_experiment_id:
            logging.info(f"New experiment detected: {experiment_payload.get('name')}")
            last_experiment_id = experiment_payload.get("experiment_id")

            # Isolated execution scope
            exec_scope = {}

            dataset_code = experiment_payload.get("dataset_code")
            preprocessing_code = experiment_payload.get("preprocessing_code")
            model_code = experiment_payload.get("model_code")

            if not all([dataset_code, preprocessing_code, model_code]):
                logging.error("Missing components in experiment payload.")
                continue

            try:
                # 1. Execute Dataset Code
                exec(dataset_code, exec_scope)
                # Expects a function `load_data()`
                if "load_data" not in exec_scope:
                    raise ValueError("dataset_code must define a 'load_data' function")
                raw_data = exec_scope["load_data"]()

                # 2. Execute Preprocessing Code
                exec(preprocessing_code, exec_scope)
                # Expects a function `preprocess(data)`
                if "preprocess" not in exec_scope:
                    raise ValueError("preprocessing_code must define a 'preprocess' function")
                X, y = exec_scope["preprocess"](raw_data)

                # 3. Execute Model Code
                exec(model_code, exec_scope)
                # Expects a class `DynamicModel`
                if "DynamicModel" not in exec_scope:
                    raise ValueError("model_code must define a 'DynamicModel' class")
                dynamic_model_instance = exec_scope["DynamicModel"]()

                # Create the Flower client wrapping the dynamically injected class
                class DynamicClient(fl.client.NumPyClient):
                    def get_parameters(self, config):
                        return dynamic_model_instance.get_parameters(config)

                    def fit(self, parameters, config):
                        dynamic_model_instance.set_parameters(parameters)
                        return dynamic_model_instance.fit(X, y)

                    def evaluate(self, parameters, config):
                        dynamic_model_instance.set_parameters(parameters)
                        return dynamic_model_instance.evaluate(X, y)

                # Connect to Flower Server
                logging.info(f"Connecting to Flower server at {FLOWER_SERVER_URL}")
                fl.client.start_numpy_client(
                    server_address=FLOWER_SERVER_URL,
                    client=DynamicClient(),
                )
                logging.info("Federated training completed for this experiment.")

            except Exception as e:
                logging.error(f"Error executing dynamic code: {e}")
        else:
            if not experiment_payload:
                logging.info("No active experiment found.")
            else:
                logging.info("Waiting for a new experiment.")

        time.sleep(10)

if __name__ == "__main__":
    main()
