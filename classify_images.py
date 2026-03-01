import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.layers import Flatten

# --- Configuration ---

# Define paths relative to the script location.
# IMPORTANT: Update this path if your model is in a different directory (e.g., 'model/').
CLASSIFIER_MODEL_PATH = os.path.join('model', 'best_head_model_float16_129mb.keras')
INPUT_DIR = 'input'
OUTPUT_DIR = 'output'

# --- CRITICAL FIX ---
# The error "expected ... input shape to have value 25088" proves the model
# was trained on features from 224x224 images.
# VGG16 with 224x224 input -> 7x7x512 feature map -> flattened to 25,088 features.
# We MUST use the same image size during inference to match this shape.
IMAGE_SIZE = (224, 224)

# The class names must be in the same order the model was trained on.
# This corresponds to the alphabetical order of the subdirectories during training.
CLASS_NAMES = ['health', 'sick', 'tb']

def classify_images():
    """
    Classifies images from the input directory using a two-step process and
    copies them to their respective class folders in the output directory.
    """
    print("--- Starting Image Classification (Two-Step Inference) ---")

    # 1. Initialize the VGG16 base model for feature extraction
    try:
        print(f"Loading VGG16 base model with input shape {IMAGE_SIZE}x3...")
        # Use the corrected input shape that matches the trained model's features
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
        base_model.trainable = False
        print("VGG16 base model loaded successfully.")
    except Exception as e:
        print(f"Error loading VGG16 base model: {e}")
        return

    # 2. Load your trained classifier head
    try:
        print(f"Loading trained classifier head from: {CLASSIFIER_MODEL_PATH}")
        classifier_model = tf.keras.models.load_model(CLASSIFIER_MODEL_PATH)
        print("Classifier head loaded successfully.")
    except Exception as e:
        print(f"Error loading classifier head model: {e}")
        print("Please ensure the CLASSIFIER_MODEL_PATH variable at the top of the script is correct.")
        return

    # 3. Create output directories if they don't exist
    for class_name in CLASS_NAMES:
        class_path = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(class_path, exist_ok=True)
    print(f"Ensured output directories exist in: {OUTPUT_DIR}")

    # 4. Get list of images to classify
    try:
        image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            print(f"No images found in '{INPUT_DIR}'. Please add images to classify.")
            return
        print(f"Found {len(image_files)} images to classify.")
    except FileNotFoundError:
        print(f"Error: The '{INPUT_DIR}' directory was not found. Please create it and add images.")
        return

    # 5. Process each image
    flatten_layer = Flatten()
    for filename in image_files:
        img_path = os.path.join(INPUT_DIR, filename)

        try:
            # Load and preprocess the image, resizing to the correct dimensions
            img = image.load_img(img_path, target_size=IMAGE_SIZE)
            img_array = image.img_to_array(img)
            img_batch = np.expand_dims(img_array, axis=0)
            img_preprocessed = preprocess_input(img_batch)

            # Step 1: Extract features with VGG16
            features = base_model.predict(img_preprocessed, verbose=0)
            
            # Step 2: Flatten the features
            flattened_features = flatten_layer(features)

            # Step 3: Predict using your classifier head
            predictions = classifier_model.predict(flattened_features, verbose=0)
            predicted_index = np.argmax(predictions[0])
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = np.max(predictions[0]) * 100

            print(f"-> Classifying '{filename}': {predicted_class} ({confidence:.2f}% confidence)")

            # Copy the file to the correct output directory
            destination_path = os.path.join(OUTPUT_DIR, predicted_class, filename)
            shutil.copy(img_path, destination_path)

        except Exception as e:
            print(f"Could not process file '{filename}'. Error: {e}")

    print("\n--- Classification Complete ---")
    print(f"All images have been processed and copied to the '{OUTPUT_DIR}' directory.")
    print(f"Original images remain in the '{INPUT_DIR}' directory.")


if __name__ == '__main__':
    classify_images()