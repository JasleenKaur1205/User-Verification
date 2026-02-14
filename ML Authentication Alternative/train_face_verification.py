import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import tensorflow.keras.backend as K

# Load dataset splits
X_train = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\train_embeddings.npy")
X_test = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\test_embeddings.npy")
X_val = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\val_embeddings.npy")

y_train = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\train_labels.npy")
y_test = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\test_labels.npy")
y_val = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\val_labels.npy")

# Siamese Network: Define distance function
def euclidean_distance(vectors):
    x, y = vectors
    return K.sqrt(K.sum(K.square(x - y), axis=1, keepdims=True))

# Define the base network
input_dim = X_train.shape[1]
base_input = Input(shape=(input_dim,))
x = Dense(256, activation='relu')(base_input)
x = Dense(128, activation='relu')(x)
base_network = Model(base_input, x)

# Create Siamese pairs
input_a = Input(shape=(input_dim,))
input_b = Input(shape=(input_dim,))

processed_a = base_network(input_a)
processed_b = base_network(input_b)

distance = Lambda(euclidean_distance)([processed_a, processed_b])
output = Dense(1, activation="sigmoid")(distance)

# Define Siamese model
siamese_model = Model(inputs=[input_a, input_b], outputs=output)
siamese_model.compile(loss="binary_crossentropy", optimizer=Adam(learning_rate=0.0005), metrics=["accuracy"])

# Generate training pairs
def create_pairs(X, y):
    """Creates positive and negative pairs for training."""
    pairs, labels = [], []
    num_classes = len(np.unique(y))
    class_indices = {i: np.where(y == i)[0] for i in range(num_classes)}

    for i in range(len(X)):
        positive_idx = np.random.choice(class_indices[y[i]])  # Positive pair
        negative_class = np.random.choice([cls for cls in range(num_classes) if cls != y[i]])
        negative_idx = np.random.choice(class_indices[negative_class])  # Negative pair

        pairs.append([X[i], X[positive_idx]])
        labels.append(1)  # Same class (positive pair)

        pairs.append([X[i], X[negative_idx]])
        labels.append(0)  # Different class (negative pair)

    return np.array(pairs), np.array(labels)

# Create pairs
(X_train_pairs, y_train_pairs) = create_pairs(X_train, y_train)
(X_test_pairs, y_test_pairs) = create_pairs(X_test, y_test)
(X_val_pairs, y_val_pairs) = create_pairs(X_val, y_val)

# Reshape for model input
X_train_A, X_train_B = X_train_pairs[:, 0], X_train_pairs[:, 1]
X_test_A, X_test_B = X_test_pairs[:, 0], X_test_pairs[:, 1]
X_val_A, X_val_B = X_val_pairs[:, 0], X_val_pairs[:, 1]

# Train the Siamese model
history = siamese_model.fit(
    [X_train_A, X_train_B], y_train_pairs,
    validation_data=([X_val_A, X_val_B], y_val_pairs),
    epochs=50,
    batch_size=32
)

# Save the trained model
model_path = r"C:\Users\wisdo\Documents\ML Authentication Alternative\siamese_face_verification.h5"
siamese_model.save(model_path)

print(f"✅ Face Verification model trained and saved at: {model_path}")
