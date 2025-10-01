import tensorflow as tf

def create_model():
    """
    Create and compile a simple neural network model.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),  # Flatten 28x28 MNIST images into 1D
        tf.keras.layers.Dense(64, activation='relu'),   # Hidden layer
        tf.keras.layers.Dense(10, activation='softmax') # Output layer for 10 digits
    ])

    # Compile with optimizer, loss function, and evaluation metric
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
