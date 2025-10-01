import requests
import numpy as np
from model import create_model
import tensorflow as tf

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress INFO and WARNING logs

# Server URL
SERVER_URL = "http://127.0.0.1:5000"

# Load MNIST data for local training (only small subset for demo)
(x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
x_train, y_train = x_train[:2000] / 255.0, y_train[:2000]  # Normalize and use first 2000 images

# ----------------------------
# Step 1: Fetch Global Model
# ----------------------------
def get_global_model():
    print("[CLIENT] Requesting global model from server...")
    response = requests.get(f"{SERVER_URL}/get-global-model")
    weights = [np.array(w) for w in response.json()['weights']]
    print("[CLIENT] Received global model weights from server.\n")

    model = create_model()
    model.set_weights(weights)  # Load server weights into local model
    return model

# ----------------------------
# Step 2: Send Updated Model
# ----------------------------
def send_client_update(model):
    print("[CLIENT] Sending updated model weights to server...")
    weights = model.get_weights()
    weights_list = [w.tolist() for w in weights]  # Convert numpy arrays to lists
    response = requests.post(f"{SERVER_URL}/send-updates", json={'weights': weights_list})

    print(f"[CLIENT] Server Response: {response.json()}\n")

# ----------------------------
# Main Flow
# ----------------------------
if __name__ == '__main__':
    # Fetch the current global model
    model = get_global_model()

    # Train locally on client's private data
    print("[CLIENT] Starting local training on private dataset...")
    model.fit(x_train, y_train, epochs=1, batch_size=32, verbose=2)
    print("[CLIENT] Local training complete.\n")

    # Send updated model to server
    send_client_update(model)
