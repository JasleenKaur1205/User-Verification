import os
import numpy as np
import cv2
from keras_facenet import FaceNet
from tensorflow.keras.preprocessing.image import img_to_array
from collections import Counter

# Load FaceNet model
facenet = FaceNet()
print("✅ FaceNet model loaded successfully!")

# Paths
filtered_data_dir = r"C:\Users\wisdo\Documents\ML Authentication Alternative\Dataset\filtered_data"
output_embeddings = r"C:\Users\wisdo\Documents\ML Authentication Alternative\extracted_embeddings.npy"
output_labels = r"C:\Users\wisdo\Documents\ML Authentication Alternative\extracted_labels.npy"

def preprocess_image(image_path):
    """Loads and preprocesses an image for FaceNet."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Error loading image: {image_path}")
        return None
    image = cv2.resize(image, (160, 160))  # Resize to FaceNet input size
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image.astype('float32')
    image /= 255  # Normalize
    return image

def extract_embeddings(data_dir):
    """Extracts embeddings from images and filters out users with <2 images."""
    embeddings = []
    labels = []
    label_dict = {}
    current_label = 0
    user_image_count = Counter()

    # First pass: Count images per user
    for person in os.listdir(data_dir):
        person_path = os.path.join(data_dir, person)
        if os.path.isdir(person_path):
            user_image_count[person] = len(os.listdir(person_path))

    # Second pass: Extract embeddings only for users with at least 2 images
    for person, count in user_image_count.items():
        if count < 2:
            print(f"❌ Skipping {person} (only {count} image)")
            continue  # Skip users with fewer than 2 images

        person_path = os.path.join(data_dir, person)
        label_dict[person] = current_label
        current_label += 1  # Assign a unique integer label

        for img in os.listdir(person_path):
            img_path = os.path.join(person_path, img)
            if os.path.isfile(img_path):
                img_array = preprocess_image(img_path)
                if img_array is not None:
                    embedding = facenet.embeddings(img_array)
                    embeddings.append(embedding.flatten())  # Convert to 1D array
                    labels.append(label_dict[person])

    return np.array(embeddings), np.array(labels)

# Extract and save embeddings
X, y = extract_embeddings(filtered_data_dir)
np.save(output_embeddings, X)
np.save(output_labels, y)

print(f"✅ Embeddings extracted and saved successfully!\n📊 Total Samples: {X.shape[0]}, Embedding Size: {X.shape[1]}")
