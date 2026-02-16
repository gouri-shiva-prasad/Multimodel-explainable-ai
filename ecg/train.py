import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import BatchNormalization, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, InputLayer

# --- Constants ---
IMG_SIZE = 128
CATEGORIES = [
    'Normal Person ECG Images (284x12=3408)',
    'ECG Images of Patient that have abnormal heartbeat (233x12=2796)',
    'ECG Images of Myocardial Infarction Patients (240x12=2880)',
    'ECG Images of Patient that have History of MI (172x12=2064)'
]
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ecg_model.h5')


def load_data(data_dir):
    data = []
    labels = []
    print(f"Searching for data in: {data_dir}")
    
    if not os.path.exists(data_dir):
        print(f"ERROR: Data directory not found: {data_dir}")
        return np.array([]), np.array([])

    print("Starting to load ALL images from each category...")

    for i, category in enumerate(CATEGORIES):
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            print(f"Warning: Folder not found at {path}")
            continue

        image_files_to_load = os.listdir(path)
        print(f"Loading {len(image_files_to_load)} images from '{category}'...")

        for img_file in image_files_to_load:
            try:
                img_path = os.path.join(path, img_file)
                img_array = cv2.imread(img_path)
                if img_array is None:
                    continue
                resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                data.append(resized_array)
                labels.append(i)
            except Exception as e:
                print(f"Error processing image {img_file}: {e}")

    print(f"\nSuccessfully loaded a total of {len(data)} images.")
    return np.array(data), np.array(labels)


def build_model():
    model = Sequential()
    model.add(InputLayer(input_shape=(IMG_SIZE, IMG_SIZE, 3)))
    model.add(Conv2D(32, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(len(CATEGORIES), activation='softmax'))
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def train_ecg_model(data_dir):
    data, labels = load_data(data_dir)
    
    if len(data) == 0:
        print("No data found. Aborting training.")
        return None

    data = data / 255.0
    
    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print("\nData preparation complete.")
    print("Shape of training data:", x_train.shape)
    
    model = build_model()
    model.summary()

    print("\nStarting model training...")
    history = model.fit(x_train, y_train,
                        epochs=25,
                        validation_data=(x_test, y_test))
    print("Model training complete.")
    
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nFinal Test Accuracy: {accuracy * 100:.2f}%")
    
    # Save the model
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model

def get_ecg_model():
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    return None

if __name__ == "__main__":
    # Data is in the 'MAIN_ECG_DATA' folder relative to this script
    # This folder contains the 4 category subfolders with ECG images
    dataset_path = os.path.join(os.path.dirname(__file__), 'MAIN_ECG_DATA')
    train_ecg_model(dataset_path)
