import pennylane as qml
import numpy as np
import tensorflow as tf
from tensorflow import keras

n_qubits = 16
n_layers = 2
dev = qml.device("lightning.qubit", wires=n_qubits)# Using lightning to speed up the process
rand_params = np.random.uniform(high=2 * np.pi, size=(n_layers, n_qubits))

@qml.qnode(dev)
def circuit(phi):
    for j in range(n_qubits):
        qml.RY(np.pi * phi[j], wires=j)
    qml.templates.layers.RandomLayers(rand_params, wires=list(range(n_qubits)))
    return [qml.expval(qml.PauliZ(j)) for j in range(n_qubits)]

def quanv(image):
    out = np.zeros((16, 16, 4)) 

    # Loop over the coordinates of the top-left pixel of 4x4 squares with stride 4
    for j in range(0, 61, 4):
        for k in range(0, 61, 4):
            if j + 3 < 64 and k + 3 < 64:
                # Processing a squared 4x4 region of the image with a quantum circuit
                q_results = circuit(
                    [
                        image[j, k, 0],
                        image[j, k + 1, 0],
                        image[j, k + 2, 0],
                        image[j, k + 3, 0],
                        image[j + 1, k, 0],
                        image[j + 1, k + 1, 0],
                        image[j + 1, k + 2, 0],
                        image[j + 1, k + 3, 0],
                        image[j + 2, k, 0],
                        image[j + 2, k + 1, 0],
                        image[j + 2, k + 2, 0],
                        image[j + 2, k + 3, 0],
                        image[j + 3, k, 0],
                        image[j + 3, k + 1, 0],
                        image[j + 3, k + 2, 0],
                        image[j + 3, k + 3, 0]
                    ]
                )
                # Assigning expectation values to different channels of the output pixel (j/4, k/4)
                for c in range(4):
                    out[j // 4, k // 4, c] = q_results[c]
    return out

def complexModel():
    model = keras.models.Sequential([
        keras.layers.InputLayer(input_shape=(16, 16, 4)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.2),
        
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.2), 
        keras.layers.Dense(2, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    # load weights 
    model.load_weights("models/qc_model.h5")
    return model