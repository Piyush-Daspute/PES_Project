from flask import Flask, request, jsonify
import numpy as np
from model import create_model

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress INFO and WARNING logs

import logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)  # Show only errors from Flask


# Initialize Flask app
app = Flask(__name__)

# Step 1: Create a global model at the server
global_model = create_model()
print("\n[SERVER] Server initialized with a new global model.\n")

@app.route('/get-global-model', methods=['GET'])
def get_global_model():
    """
    Endpoint to send the current global model weights to the client.
    """
    weights = global_model.get_weights()  # Get list of numpy arrays
    print("[SERVER] Sending current global model weights to a client.")
    return jsonify({'weights': [w.tolist() for w in weights]})  # Convert numpy arrays to lists for JSON transfer

@app.route('/send-updates', methods=['POST'])
def receive_client_update():
    """
    Endpoint to receive updated client weights, 
    average them with the current global weights, 
    and update the global model.
    """
    data = request.json
    client_weights = [np.array(w) for w in data['weights']]  # Convert back to numpy arrays

    print("[SERVER] Received updated weights from a client. Aggregating...")

    # Simple averaging of global and client weights (basic FedAvg with 1 client)
    new_weights = []
    for gw, cw in zip(global_model.get_weights(), client_weights):
        new_weights.append((gw + cw) / 2.0)

    # Update global model
    global_model.set_weights(new_weights)
    print("[SERVER] Global model updated successfully!\n")

    return jsonify({'message': 'Global model updated successfully!'})

if __name__ == '__main__':
    print("[SERVER] Starting server on http://127.0.0.1:5000\n")
    app.run(port=5000)  # Flask runs on port 5000
