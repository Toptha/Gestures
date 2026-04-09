"""
Sign Language Dataset Extractor
---------------------------------
Parses WLASL_v0.3.json and extracts normalized sequence coordinates using MediaPipe.
"""

import json
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- CONFIGURATION ---
JSON_PATH = "WLASL_v0.3.json"
VIDEO_DIR = "mp4/videos"  # Corrected route for Kaggle subfolder extraction
OUTPUT_X = "dataset_X.npy"
OUTPUT_Y = "dataset_Y.npy"
LABEL_MAP_FILE = "label_map.json"

# Target vocabulary size to prevent impossibly long training times.
# Start with 10 random but distinct common words.
TARGET_WORDS = ['hello', 'thank you', 'book', 'computer', 'deaf', 'fine', 'help', 'no', 'yes', 'please']
SEQUENCE_LENGTH = 30  # Pad or trim all actions to 30 frames
FEATURES_PER_FRAME = 21 * 3 * 2 # 21 landmarks * 3 coords (x,y,z) * 2 hands = 126

# Initialize MediaPipe
MODEL_PATH = 'hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_landmarks(hand_landmarks_list):
    """ Flattens detected hands into a 126-element array. Normalized spatially to the wrist. """
    out = np.zeros(FEATURES_PER_FRAME) # 126 zeros default
    
    if len(hand_landmarks_list) > 0:
        # Hand 1
        base_x, base_y, base_z = hand_landmarks_list[0][0].x, hand_landmarks_list[0][0].y, hand_landmarks_list[0][0].z
        h1 = np.array([[lm.x - base_x, lm.y - base_y, lm.z - base_z] for lm in hand_landmarks_list[0]]).flatten()
        out[:len(h1)] = h1
        
    if len(hand_landmarks_list) > 1:
        # Hand 2
        base_x, base_y, base_z = hand_landmarks_list[1][0].x, hand_landmarks_list[1][0].y, hand_landmarks_list[1][0].z
        h2 = np.array([[lm.x - base_x, lm.y - base_y, lm.z - base_z] for lm in hand_landmarks_list[1]]).flatten()
        out[63:63+len(h2)] = h2
        
    return out

def process_wlasl():
    if not os.path.exists(JSON_PATH):
        print(f"Error: Could not find {JSON_PATH}")
        return

    with open(JSON_PATH, 'r') as f:
        data = json.load(f)

    # Filter to target words only
    vocabulary = {word['gloss']: word['instances'] for word in data if word['gloss'] in TARGET_WORDS}
    
    # Create integer mapping
    label_map = {word: idx for idx, word in enumerate(vocabulary.keys())}
    # Save it for inference later
    with open(LABEL_MAP_FILE, 'w') as f:
        json.dump(label_map, f)
        
    print(f"Target Vocabulary ({len(vocabulary)} words): {list(vocabulary.keys())}")
    
    detector = vision.HandLandmarker.create_from_options(options)
    
    X_data = []
    Y_data = []
    
    missing_videos = 0
    processed_videos = 0

    global_timestamp_ms = 0

    for word, instances in vocabulary.items():
        label_idx = label_map[word]
        
        for instance in instances:
            video_id = instance['video_id']
            vid_path = os.path.join(VIDEO_DIR, f"{video_id}.mp4")
            
            if not os.path.exists(vid_path):
                missing_videos += 1
                continue
                
            print(f"Processing '{word}': {vid_path}")
            
            cap = cv2.VideoCapture(vid_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            time_step = int(1000 / fps)
            
            start_frame = instance.get('frame_start', 1)
            end_frame = instance.get('frame_end', -1)
            
            sequence_landmarks = []
            frame_idx = 1
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if frame_idx >= start_frame:
                    if end_frame != -1 and frame_idx > end_frame:
                        break
                        
                    # Process Frame
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    
                    # Ensure timestamp constantly increases across all videos
                    global_timestamp_ms += time_step
                    
                    results = detector.detect_for_video(mp_image, global_timestamp_ms)
                    
                    lm_array = extract_landmarks(results.hand_landmarks)
                    sequence_landmarks.append(lm_array)
                    
                frame_idx += 1
            cap.release()
            
            # Post-Process sequence length padding/trimming
            seq = np.array(sequence_landmarks)
            if len(seq) == 0:
                continue
                
            if len(seq) > SEQUENCE_LENGTH:
                # Trim evenly
                indices = np.linspace(0, len(seq)-1, SEQUENCE_LENGTH, dtype=int)
                seq = seq[indices]
            else:
                # Pad with zeros at the end
                padding = SEQUENCE_LENGTH - len(seq)
                seq = np.pad(seq, ((0, padding), (0, 0)), mode='constant')
                
            X_data.append(seq)
            Y_data.append(label_idx)
            processed_videos += 1

    detector.close()
    
    print("--------------------------------------------------")
    print(f"Total Videos Processed: {processed_videos}")
    print(f"Total Videos Missing from '{VIDEO_DIR}' folder: {missing_videos}")
    
    if processed_videos > 0:
        X = np.array(X_data)
        Y = np.array(Y_data)
        np.save(OUTPUT_X, X)
        np.save(OUTPUT_Y, Y)
        print(f"Saved successfully! X shape: {X.shape}, Y shape: {Y.shape}")
    else:
        print("\n[!] CRITICAL: No videos were successfully processed.")
        print(f"Make sure you downloaded the Kaggle videos and extracted the .mp4 files into the '{VIDEO_DIR}' folder here!")

if __name__ == "__main__":
    process_wlasl()
