import numpy as np
from sklearn.model_selection import train_test_split

# Load extracted embeddings
X = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\extracted_embeddings.npy")
y = np.load(r"C:\Users\wisdo\Documents\ML Authentication Alternative\extracted_labels.npy")

# Split dataset (60% train, 20% test, 20% validation)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_test, X_val, y_test, y_val = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# Save the splits
np.save(r"C:\Users\wisdo\Documents\ML Authentication Alternative\train_embeddings.npy", X_train)
np.save(r"C:\Users\wisdo\Documents\ML Authentication Alternative\test_embeddings.npy", X_test)
np.save(r"C:\Users\wisdo\Documents\ML Authentication Alternative\val_embeddings.npy", X_val)

np.save(r"C:\Users\wisdo\Documents\ML Authentication Alternative\train_labels.npy", y_train)
np.save(r"C:\Users\wisdo\Documents\ML Authentication Alternative\test_labels.npy", y_test)
np.save(r"C:\Users\wisdo\Documents\ML Authentication Alternative\val_labels.npy", y_val)

print("✅ Dataset split successfully!")
print(f"📊 Train: {X_train.shape[0]}, Test: {X_test.shape[0]}, Validation: {X_val.shape[0]}")

