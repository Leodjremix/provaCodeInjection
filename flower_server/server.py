import flwr as fl

if __name__ == "__main__":
    print("Starting Flower Server...")
    # Using simple aggregate functions to start with
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3),
    )
