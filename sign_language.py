"""
Sign Language Translator Module
-------------------------------------
Actively tracks hand landmarks without issuing simulated mouse clicks.
Ready for gesture classification logic (e.g. RNN, SVM, or heuristic tree) to be implemented.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import os
import sys
import tkinter as tk
import threading
import urllib.request
import customtkinter as ctk
from PIL import Image, ImageTk
import json
import numpy as np

try:
    from tensorflow.keras.models import load_model
    HAS_TF = True
except ImportError:
    HAS_TF = False

# Set UI Theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("green")  # Let's give it a distinct green UI theme

MODEL_PATH = 'hand_landmarker.task'

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe Hand Landmarker model...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            MODEL_PATH
        )

class CameraThread:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret, self.frame = self.cap.read()
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            if self.ret:
                return self.ret, self.frame.copy()
            return False, None

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()

class SignLanguageApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Sign Language Translator v1.0")
        self.geometry("950x600")

        self.latest_hand_landmarks = None
        self.p_time = 0
        self.last_timestamp_ms = 0
        
        # Sequence Tracking for AI Inference
        self.sequence_buffer = []
        self.current_sentence = []
        
        # Load Model
        if HAS_TF and os.path.exists("action_model.h5") and os.path.exists("label_map.json"):
            self.model = load_model("action_model.h5")
            with open("label_map.json", "r") as f:
                self.label_map = json.load(f)
            self.actions = {v: k for k, v in self.label_map.items()}
            print(f"Loaded AI Model covering parameters: {list(self.actions.values())}")
        else:
            self.model = None
            self.actions = {}
        
        self.build_ui()
        self.init_camera_and_ai()
        self.update_video()

    def build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---------------- SIDEBAR ----------------
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(5, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="ASL Translator", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.status_label = ctk.CTkLabel(self.sidebar, text="Status: Starting...", font=ctk.CTkFont(size=14))
        self.status_label.grid(row=1, column=0, padx=20, pady=10)

        # Translation Readout Frame
        self.translation_display = ctk.CTkLabel(self.sidebar, text="Sign: ---", font=ctk.CTkFont(size=18, weight="bold"), text_color="#2FA572")
        self.translation_display.grid(row=2, column=0, padx=20, pady=10)
        
        self.fps_label = ctk.CTkLabel(self.sidebar, text="FPS: 0", font=ctk.CTkFont(size=12))
        self.fps_label.grid(row=3, column=0, padx=20, pady=10)

        self.record_button = ctk.CTkButton(self.sidebar, text="Start Recording Data", fg_color="transparent", border_width=2)
        self.record_button.grid(row=5, column=0, padx=20, pady=(10, 20), sticky="s")

        # ---------------- MAIN PANEL ----------------
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.video_frame.grid_columnconfigure(0, weight=1)
        self.video_frame.grid_rowconfigure(0, weight=1)

        self.video_label = tk.Label(self.video_frame, bg="#242424", borderwidth=0)
        self.video_label.grid(row=0, column=0, sticky="nsew")

    def init_camera_and_ai(self):
        ensure_model()
        
        def result_callback(result, output_image, timestamp_ms):
            if result.hand_landmarks:
                self.latest_hand_landmarks = result.hand_landmarks  # Store full list to pass to feature extractor!
            else:
                self.latest_hand_landmarks = None

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2, # Sign language usually requires tracking both hands!
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=result_callback
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        
        self.cap = CameraThread(src=0, width=1280, height=720)
        if not self.cap.ret:
            self.status_label.configure(text="Status: Camera Error", text_color="red")
        else:
            self.status_label.configure(text="Status: Tracking Active", text_color="green")

    def extract_features(self, hand_landmarks_list):
        out = np.zeros(126) # 21 * 3 * 2
        if len(hand_landmarks_list) > 0:
            base_x, base_y, base_z = hand_landmarks_list[0][0].x, hand_landmarks_list[0][0].y, hand_landmarks_list[0][0].z
            h1 = np.array([[lm.x - base_x, lm.y - base_y, lm.z - base_z] for lm in hand_landmarks_list[0]]).flatten()
            out[:len(h1)] = h1
        if len(hand_landmarks_list) > 1:
            base_x, base_y, base_z = hand_landmarks_list[1][0].x, hand_landmarks_list[1][0].y, hand_landmarks_list[1][0].z
            h2 = np.array([[lm.x - base_x, lm.y - base_y, lm.z - base_z] for lm in hand_landmarks_list[1]]).flatten()
            out[63:63+len(h2)] = h2
        return out

    def update_video(self):
        success, raw_img = self.cap.read()
        if success and raw_img is not None:
            img = cv2.flip(raw_img, 1)
            h, w, _ = img.shape
            
            img_rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb_frame)
            
            current_timestamp_ms = int(time.time() * 1000)
            if current_timestamp_ms <= self.last_timestamp_ms:
                current_timestamp_ms = self.last_timestamp_ms + 1
            self.last_timestamp_ms = current_timestamp_ms
            
            self.detector.detect_async(mp_image, current_timestamp_ms)
            
            detected_sign = "---"
            confidence = 0.0
            
            current_landmarks = self.latest_hand_landmarks
            if current_landmarks is not None:
                # Update Buffer
                try:
                    lm_array = self.extract_features(current_landmarks)
                    self.sequence_buffer.append(lm_array)
                    self.sequence_buffer = self.sequence_buffer[-30:] # Keep last 30 frames
                    
                    # Perform AI Inference
                    if len(self.sequence_buffer) == 30 and self.model is not None:
                        res = self.model.predict(np.expand_dims(self.sequence_buffer, axis=0), verbose=0)[0]
                        predicted_idx = int(np.argmax(res))
                        confidence = float(res[predicted_idx])
                        
                        if confidence > 0.6: # Threshold lowered slightly since it's an infant model
                            detected_sign = self.actions.get(predicted_idx, "---")
                    
                    lm_list = []
                    if len(current_landmarks) > 0 and current_landmarks[0] is not None:
                        for id, lm in enumerate(current_landmarks[0]):
                            cx, cy = int(lm.x * w), int(lm.y * h)
                            lm_list.append((id, cx, cy))
                            cv2.circle(img_rgb_frame, (cx, cy), 4, (255, 0, 0), cv2.FILLED)
                        
                        connections = [
                            (0, 1), (1, 2), (2, 3), (3, 4),           
                            (0, 5), (5, 6), (6, 7), (7, 8),           
                            (5, 9), (9, 10), (10, 11), (11, 12),      
                            (9, 13), (13, 14), (14, 15), (15, 16),    
                            (13, 17), (17, 18), (18, 19), (19, 20),   
                            (0, 17)                                   
                        ]
                        for start_idx, end_idx in connections:
                            pt1 = (lm_list[start_idx][1], lm_list[start_idx][2])
                            pt2 = (lm_list[end_idx][1], lm_list[end_idx][2])
                            cv2.line(img_rgb_frame, pt1, pt2, (255, 0, 0), 2)
                except Exception as e:
                    print(f"Tracking error caught safely: {e}")

            # Draw AI info
            if self.model is None:
                detected_sign = "Model Unloaded/Missing"
            else:
                cv2.putText(img_rgb_frame, f'Conf: {int(confidence*100)}%', (20, 120), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 255), 2)

            self.translation_display.configure(text=f"Sign: {detected_sign}")
            
            c_time = time.time()
            fps = 1 / (c_time - self.p_time) if (c_time - self.p_time) > 0 else 0
            self.p_time = c_time
            self.fps_label.configure(text=f"FPS: {int(fps)}")
            
            win_w = self.video_frame.winfo_width()
            win_h = self.video_frame.winfo_height()
            
            if win_w > 10 and win_h > 10:
                ratio = min(win_w / w, win_h / h)
                new_w = max(1, int(w * ratio))
                new_h = max(1, int(h * ratio))
                img_rgb_frame = cv2.resize(img_rgb_frame, (new_w, new_h))
                
            pil_image = Image.fromarray(img_rgb_frame)
            self.tk_image = ImageTk.PhotoImage(image=pil_image)
            self.video_label.configure(image=self.tk_image)

        self.after(16, self.update_video)

    def on_closing(self):
        try:
            self.cap.release()
        except:
            pass
        try:
            self.detector.close()
        except:
            pass
        self.destroy()

if __name__ == "__main__":
    app = SignLanguageApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
