import numpy as np
import os
from itertools import combinations
from tqdm import tqdm
from sklearn.utils import shuffle

# Load embeddings and labels
embedding_path = r"C:\Users\wisdo\Documents\ML Authentication Alternative\test_embeddings.npy"
label_path = r"C:\Users\wisdo\Documents\ML Authentication Alternative\test_labels.npy"

embeddings = np.load(embedding_path)
labels = np.load(label_path)

print(f"✅ Loaded embeddings shape: {embeddings.shape}")
print(f"✅ Loaded labels shape: {labels.shape}")

# Create a mapping from label to embeddings
label_to_indices = {}
for idx, label in enumerate(labels):
    label = str(label)
    if label not in label_to_indices:
        label_to_indices[label] = []
    label_to_indices[label].append(idx)

positive_pairs = []
negative_pairs = []

# Generate positive pairs (same person)
print("🔁 Generating positive pairs...")
for label, indices in tqdm(label_to_indices.items()):
    if len(indices) < 2:
        continue
    for i, j in combinations(indices, 2):
        positive_pairs.append([embeddings[i], embeddings[j]])

# Generate negative pairs (different people)
print("🔁 Generating negative pairs...")
all_labels = list(label_to_indices.keys())
num_positive = len(positive_pairs)
while len(negative_pairs) < num_positive:
    label1, label2 = np.random.choice(all_labels, 2, replace=False)
    idx1 = np.random.choice(label_to_indices[label1])
    idx2 = np.random.choice(label_to_indices[label2])
    negative_pairs.append([embeddings[idx1], embeddings[idx2]])

# Create final datasets
pairs = positive_pairs + negative_pairs
labels = [1] * len(positive_pairs) + [0] * len(negative_pairs)

pairs = np.array(pairs)
labels = np.array(labels)

# Shuffle the dataset
pairs, labels = shuffle(pairs, labels, random_state=42)

# Save the pairs
out_pair_path = r"C:\Users\wisdo\Documents\ML Authentication Alternative\X_test_pairs.npy"
out_label_path = r"C:\Users\wisdo\Documents\ML Authentication Alternative\y_test_pairs.npy"

np.save(out_pair_path, pairs)
np.save(out_label_path, labels)

print(f"✅ Saved balanced test pairs: {pairs.shape}")
print(f"✅ Saved labels: {labels.shape}")


