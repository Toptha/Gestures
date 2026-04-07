"""
Gesture Control Desktop Application
-------------------------------------
Requirements:
    pip install opencv-python mediapipe pyautogui pynput customtkinter Pillow

Usage:
    Run the script using Python. Ensure your webcam is connected.
    - Index Finger Tip: Move the cursor.
    - Thumb + Middle Finger Tip: Left Click.
    - Thumb + Index Finger Tip: Right Click.
    - Closed Fist (all fingertips below joints): Open On-Screen Keyboard.
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput.mouse import Controller, Button
import time
import math
import os
import sys
import urllib.request
import threading
import subprocess
import tkinter as tk
import customtkinter as ctk
from PIL import Image, ImageTk

# Set UI Theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# Model path for MediaPipe Tasks
MODEL_PATH = 'hand_landmarker.task'

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe Hand Landmarker model...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            MODEL_PATH
        )
        print("Download complete.")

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


class GestureControlApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Touchless Gesture Control")
        self.geometry("950x600")

        # Configurations
        self.mouse = Controller()
        self.update_idletasks() # Ensure dimensions are populated
        self.screen_w = self.winfo_screenwidth()
        self.screen_h = self.winfo_screenheight()
        self.SMOOTHING = 5
        self.FRAME_REDUCTION = 100
        self.CLICK_THRESHOLD = 30
        self.CLICK_COOLDOWN = 0.4

        # State Variables
        self.prev_x, self.prev_y = 0, 0
        self.curr_x, self.curr_y = 0, 0
        self.last_left_click = 0.0
        self.last_right_click = 0.0
        self.keyboard_open = False
        
        self.latest_hand_landmarks = None
        self.p_time = 0
        self.last_timestamp_ms = 0
        
        # Build UI Architecture
        self.build_ui()
        
        # Initialize Engine
        self.init_camera_and_ai()
        
        # Start GUI Video Loop
        self.update_video()

    def build_ui(self):
        # Configure Grid Layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---------------- SIDEBAR ----------------
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(5, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="Gesture Control", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.status_label = ctk.CTkLabel(self.sidebar, text="Status: Starting...", font=ctk.CTkFont(size=14))
        self.status_label.grid(row=1, column=0, padx=20, pady=10)

        self.gesture_display = ctk.CTkLabel(self.sidebar, text="Action: None", font=ctk.CTkFont(size=14, weight="bold"), text_color="#1f6aa5")
        self.gesture_display.grid(row=2, column=0, padx=20, pady=10)
        
        self.fps_label = ctk.CTkLabel(self.sidebar, text="FPS: 0", font=ctk.CTkFont(size=12))
        self.fps_label.grid(row=3, column=0, padx=20, pady=10)

        # Placeholder for future features
        self.plugin_label = ctk.CTkLabel(self.sidebar, text="Future Plugins", font=ctk.CTkFont(size=14, underline=True))
        self.plugin_label.grid(row=4, column=0, padx=20, pady=(30, 0))
        self.plugin_switch = ctk.CTkSwitch(self.sidebar, text="Enable Modules")
        self.plugin_switch.grid(row=5, column=0, padx=20, pady=(10, 0), sticky="n")

        # ---------------- MAIN PANEL ----------------
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.video_frame.grid_columnconfigure(0, weight=1)
        self.video_frame.grid_rowconfigure(0, weight=1)

        # Use standard tk.Label to eliminate CustomTkinter Image processing warnings and speed up rendering
        self.video_label = tk.Label(self.video_frame, bg="#242424", borderwidth=0)
        self.video_label.grid(row=0, column=0, sticky="nsew")

    def init_camera_and_ai(self):
        ensure_model()
        
        # Async callback wrapper
        def result_callback(result, output_image, timestamp_ms):
            if result.hand_landmarks:
                self.latest_hand_landmarks = result.hand_landmarks[0]
            else:
                self.latest_hand_landmarks = None

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=result_callback
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        
        self.cap = CameraThread(src=0, width=640, height=480)
        if not self.cap.ret:
            self.status_label.configure(text="Status: Camera Error", text_color="red")
        else:
            self.status_label.configure(text="Status: Tracking Active", text_color="green")

    def calc_distance(self, p1, p2):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def check_fist(self, lm_list):
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        for tip, pip in zip(tips, pips):
            if lm_list[tip][2] < lm_list[pip][2]:
                return False 
        return True

    def process_movement(self, index_x, index_y, inner_w, inner_h):
        if inner_w <= 0 or inner_h <= 0:
            return
            
        mapped_x = ((index_x - self.FRAME_REDUCTION) / inner_w) * self.screen_w
        mapped_y = ((index_y - self.FRAME_REDUCTION) / inner_h) * self.screen_h
        
        mapped_x = max(0, min(self.screen_w, mapped_x))
        mapped_y = max(0, min(self.screen_h, mapped_y))
        
        self.curr_x = self.prev_x + (mapped_x - self.prev_x) / self.SMOOTHING
        self.curr_y = self.prev_y + (mapped_y - self.prev_y) / self.SMOOTHING
        
        try:
            self.mouse.position = (int(self.curr_x), int(self.curr_y))
        except Exception:
            pass 

        self.prev_x, self.prev_y = self.curr_x, self.curr_y

    def update_video(self):
        success, raw_img = self.cap.read()
        if success and raw_img is not None:
            img = cv2.flip(raw_img, 1)
            h, w, _ = img.shape
            
            # Send to AI
            img_rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb_frame)
            
            current_timestamp_ms = int(time.time() * 1000)
            if current_timestamp_ms <= self.last_timestamp_ms:
                current_timestamp_ms = self.last_timestamp_ms + 1
            self.last_timestamp_ms = current_timestamp_ms
            
            self.detector.detect_async(mp_image, current_timestamp_ms)
            
            # Graphics & Logic Application
            action_text = "None"
            action_color = "#1f6aa5"
            
            # Draw black boundary on RGB frame
            cv2.rectangle(img_rgb_frame, (self.FRAME_REDUCTION, self.FRAME_REDUCTION), 
                          (w - self.FRAME_REDUCTION, h - self.FRAME_REDUCTION), (0, 0, 0), 2)
            
            if self.latest_hand_landmarks is not None:
                # Get pixels
                lm_list = []
                for id, lm in enumerate(self.latest_hand_landmarks):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append((id, cx, cy))
                    # Draw red nodes (joints)
                    cv2.circle(img_rgb_frame, (cx, cy), 4, (255, 0, 0), cv2.FILLED)
                
                # Draw skeleton lines
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
                    (0, 5), (5, 6), (6, 7), (7, 8),           # Index
                    (5, 9), (9, 10), (10, 11), (11, 12),      # Middle
                    (9, 13), (13, 14), (14, 15), (15, 16),    # Ring
                    (13, 17), (17, 18), (18, 19), (19, 20),   # Pinky
                    (0, 17)                                   # Wrist to Pinky
                ]
                for start_idx, end_idx in connections:
                    pt1 = (lm_list[start_idx][1], lm_list[start_idx][2])
                    pt2 = (lm_list[end_idx][1], lm_list[end_idx][2])
                    cv2.line(img_rgb_frame, pt1, pt2, (255, 0, 0), 2)
                # Pointer Move
                idx_x, idx_y = lm_list[8][1], lm_list[8][2]
                self.process_movement(idx_x, idx_y, w - 2*self.FRAME_REDUCTION, h - 2*self.FRAME_REDUCTION)
                
                # Clicks
                thumb = (lm_list[4][1], lm_list[4][2])
                index = (lm_list[8][1], lm_list[8][2])
                middle = (lm_list[12][1], lm_list[12][2])
                
                d_mid = self.calc_distance(thumb, middle)
                d_ind = self.calc_distance(thumb, index)
                c_time = time.time()
                
                if self.check_fist(lm_list):
                    action_text = "Keyboard Launcher"
                    action_color = "yellow"
                    if not self.keyboard_open:
                        if os.name == 'nt':
                            # Use subprocess instead of os.system to prevent thread blocking!
                            subprocess.Popen("osk", shell=True)
                        self.keyboard_open = True
                else:
                    self.keyboard_open = False
                    if d_mid < self.CLICK_THRESHOLD:
                        action_text = "Left Click"
                        action_color = "green"
                        if c_time - self.last_left_click > self.CLICK_COOLDOWN:
                            self.mouse.click(Button.left)
                            self.last_left_click = c_time
                    elif d_ind < self.CLICK_THRESHOLD:
                        action_text = "Right Click"
                        action_color = "red"
                        if c_time - self.last_right_click > self.CLICK_COOLDOWN:
                            self.mouse.click(Button.right)
                            self.last_right_click = c_time

            # Update UI Dashboard
            self.gesture_display.configure(text=f"Action: {action_text}", text_color=action_color)
            
            c_time = time.time()
            fps = 1 / (c_time - self.p_time) if (c_time - self.p_time) > 0 else 0
            self.p_time = c_time
            self.fps_label.configure(text=f"FPS: {int(fps)}")
            
            # Render to Tkinter
            win_w = self.video_frame.winfo_width()
            win_h = self.video_frame.winfo_height()
            
            if win_w > 10 and win_h > 10:  # Valid geometry checking
                # Fast Native OpenCV Resize before PIL Conversion
                ratio = min(win_w / w, win_h / h)
                new_w = max(1, int(w * ratio))
                new_h = max(1, int(h * ratio))
                img_rgb_frame = cv2.resize(img_rgb_frame, (new_w, new_h))
                
            pil_image = Image.fromarray(img_rgb_frame)
            self.tk_image = ImageTk.PhotoImage(image=pil_image)
            self.video_label.configure(image=self.tk_image)

        # Re-trigger loop (aiming for ~60 runs/sec)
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
    app = GestureControlApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
