import customtkinter as ctk
import subprocess
import sys
import os

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class AppLauncher(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI Computer Vision Suite")
        self.geometry("600x450")
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header
        self.header = ctk.CTkLabel(self, text="Select Application", font=ctk.CTkFont(size=28, weight="bold"))
        self.header.grid(row=0, column=0, pady=(40, 20))

        # Container for cards
        self.card_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.card_frame.grid(row=1, column=0, sticky="nsew", padx=40, pady=20)
        self.card_frame.grid_columnconfigure(0, weight=1)
        self.card_frame.grid_columnconfigure(1, weight=1)

        # App 1: Gesture Control
        self.ges_frame = ctk.CTkFrame(self.card_frame, corner_radius=15, border_width=2, border_color="#1f6aa5")
        self.ges_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        self.ges_frame.grid_rowconfigure(2, weight=1)
        
        ctk.CTkLabel(self.ges_frame, text="Touchless Mouse", font=ctk.CTkFont(size=20, weight="bold")).grid(row=0, column=0, pady=(20, 10))
        ctk.CTkLabel(self.ges_frame, text="Control your PC cursor using\nhand gestures.", justify="center", font=ctk.CTkFont(size=13)).grid(row=1, column=0, pady=10, padx=20)
        self.btn_ges = ctk.CTkButton(self.ges_frame, text="Launch", font=ctk.CTkFont(size=15, weight="bold"), height=40, command=self.launch_gesture)
        self.btn_ges.grid(row=2, column=0, pady=(10, 20), padx=20, sticky="s")

        # App 2: Sign Language
        self.sign_frame = ctk.CTkFrame(self.card_frame, corner_radius=15, border_width=2, border_color="#2FA572")
        self.sign_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        self.sign_frame.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(self.sign_frame, text="Sign Language", font=ctk.CTkFont(size=20, weight="bold")).grid(row=0, column=0, pady=(20, 10))
        ctk.CTkLabel(self.sign_frame, text="Translate hand signs into\nreadable text rapidly.", justify="center", font=ctk.CTkFont(size=13)).grid(row=1, column=0, pady=10, padx=20)
        self.btn_sign = ctk.CTkButton(self.sign_frame, text="Launch", font=ctk.CTkFont(size=15, weight="bold"), height=40, fg_color="#2FA572", hover_color="#238058", command=self.launch_sign_language)
        self.btn_sign.grid(row=2, column=0, pady=(10, 20), padx=20, sticky="s")

        # Footer
        self.footer = ctk.CTkLabel(self, text="Powered by MediaPipe & OpenCV", font=ctk.CTkFont(size=12, slant="italic"), text_color="gray")
        self.footer.grid(row=2, column=0, pady=10)

    def launch_gesture(self):
        print("Launching Gesture Mouse Control...")
        subprocess.Popen([sys.executable, "gesture_control.py"])
        # Close launcher to save resources, or we can keep it open. Let's keep it open or hide it.
        # self.withdraw() # Hide it if you want

    def launch_sign_language(self):
        print("Launching Sign Language Translator...")
        subprocess.Popen([sys.executable, "sign_language.py"])

if __name__ == "__main__":
    app = AppLauncher()
    app.mainloop()
