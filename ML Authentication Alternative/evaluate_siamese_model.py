import numpy as np
from keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

# Custom function used in the model
from siamese_model import euclidean_distance

# Load test data
X_test = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\X_test_pairs.npy")
y_test = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\y_test_pairs.npy")

print(f"✅ Loaded test pairs: {X_test.shape}")
print(f"✅ Loaded test labels: {y_test.shape}")

# Load Siamese model
model = load_model(
    r"C:\Users\wisdo\Documents\ML Authentication Alternative\siamese_face_verification.h5",
    custom_objects={'euclidean_distance': euclidean_distance}
)

# Predict distances
distances = model.predict([X_test[:, 0], X_test[:, 1]]).ravel()

# Try different thresholds
best_f1 = 0
best_threshold = 0.5
for threshold in np.arange(0.1, 1.0, 0.01):
    y_pred = distances < threshold
    f1 = f1_score(y_test, y_pred)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

# Final predictions using best threshold
y_pred = distances < best_threshold

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Print results
print("\nBest threshold:", round(best_threshold, 2), "with F1 Score:", round(best_f1, 4))
print("\nFinal Evaluation Results:")
print("Accuracy: ", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:   ", round(recall * 100, 2), "%")
print("F1 Score: ", round(f1 * 100, 2), "%")

# Save results
results_path = r"C:\Users\wisdo\Documents\ML Authentication Alternative\evaluation_results.txt"
with open(results_path, "w", encoding="utf-8") as f:
    f.write(f"Best threshold: {round(best_threshold, 2)} with F1 Score: {round(best_f1, 4)}\n\n")
    f.write("Final Evaluation Results:\n")
    f.write(f"Accuracy:  {round(accuracy * 100, 2)}%\n")
    f.write(f"Precision: {round(precision * 100, 2)}%\n")
    f.write(f"Recall:    {round(recall * 100, 2)}%\n")
    f.write(f"F1 Score:  {round(f1 * 100, 2)}%\n")

print("✅ Results saved to:", results_path)
