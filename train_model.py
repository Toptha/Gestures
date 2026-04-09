"""
Sign Language LSTM Training Model
---------------------------------
Trains a lightweight Neural Network on the extracted MediaPipe sequences.
"""

import os
import json
import numpy as np
import sys

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.utils import to_categorical
except ImportError:
    print("TensorFlow is required for training. Please run:\npip install tensorflow")
    sys.exit(1)

X_PATH = "dataset_X.npy"
Y_PATH = "dataset_Y.npy"
MODEL_SAVE_PATH = "action_model.h5"
LABEL_MAP_FILE = "label_map.json"

def train():
    if not os.path.exists(X_PATH) or not os.path.exists(Y_PATH):
        print(f"Error: Could not find {X_PATH} or {Y_PATH}. Please run dataset_extractor.py first!")
        return
        
    print("Loading data...")
    X = np.load(X_PATH)
    y = np.load(Y_PATH)
    
    with open(LABEL_MAP_FILE, 'r') as f:
        label_map = json.load(f)
        
    num_classes = len(label_map)
    print(f"Loaded {len(X)} samples across {num_classes} classes.")
    
    # One-hot encode labels
    y_cat = to_categorical(y, num_classes=num_classes)
    
    # Shuffle data
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    y_cat = y_cat[indices]
    
    # Build LSTM Model Architecture
    # Input shape is (SEQUENCE_LENGTH, FEATURES_PER_FRAME) -> (30, 126)
    model = Sequential([
        LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 126)),
        Dropout(0.2),
        LSTM(128, return_sequences=False, activation='relu'),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    
    print("\n--- Model Architecture ---")
    model.summary()
    
    print("\n--- Starting Training ---")
    # Small batch size is better for small custom datasets
    model.fit(X, y_cat, epochs=100, batch_size=8, validation_split=0.1)
    
    model.save(MODEL_SAVE_PATH)
    print(f"\nTraining Complete! Model saved successfully as '{MODEL_SAVE_PATH}'")
    print("You can now connect this model directly into your sign_language.py live UI!")

if __name__ == '__main__':
    train()
