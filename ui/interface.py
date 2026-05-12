import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import threading
from core.face_detector import FaceDetector
from core.hand_detector import HandDetector

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema de Reconocimiento Visual")
        self.root.configure(bg="#0d0d1a")
        self.root.geometry("960x680")
        self.root.resizable(False, False)

        self.running = False
        self.cap = None
        self.face_det = FaceDetector()
        self.hand_det = HandDetector()

        self._build_ui()

    def _build_ui(self):
        # Título
        tk.Label(
            self.root, text="🧠 Sistema de Reconocimiento Visual",
            font=("Courier New", 18, "bold"),
            bg="#0d0d1a", fg="#00ffe1"
        ).pack(pady=(18, 4))

        tk.Label(
            self.root, text="Detección de rostros y movimiento de manos en tiempo real",
            font=("Courier New", 10), bg="#0d0d1a", fg="#888"
        ).pack(pady=(0, 12))

        # Canvas para la cámara
        self.canvas = tk.Canvas(self.root, width=720, height=480,
                                bg="#111", highlightthickness=2,
                                highlightbackground="#00ffe1")
        self.canvas.pack()

        # Panel de info
        self.info_var = tk.StringVar(value="Estado: En espera...")
        tk.Label(self.root, textvariable=self.info_var,
                 font=("Courier New", 11), bg="#0d0d1a", fg="#ffe100"
                 ).pack(pady=6)

        # Botón llamativo
        btn_frame = tk.Frame(self.root, bg="#0d0d1a")
        btn_frame.pack(pady=8)

        self.btn = tk.Button(
            btn_frame,
            text="  🚀 INICIAR CÁMARA  ",
            font=("Courier New", 14, "bold"),
            bg="#00ffe1", fg="#0d0d1a",
            activebackground="#00bfa6",
            activeforeground="#0d0d1a",
            relief="flat",
            cursor="hand2",
            padx=20, pady=10,
            bd=0,
            command=self.toggle_camera
        )
        self.btn.pack()

        # Efecto hover
        self.btn.bind("<Enter>", lambda e: self.btn.config(bg="#00bfa6"))
        self.btn.bind("<Leave>", lambda e: self.btn.config(
            bg="#00ffe1" if not self.running else "#ff4d4d"
        ))

    def toggle_camera(self):
        if not self.running:
            self.running = True
            self.btn.config(text="  ⏹ DETENER CÁMARA  ", bg="#ff4d4d", fg="white")
            self.cap = cv2.VideoCapture(0)
            threading.Thread(target=self.update_frame, daemon=True).start()
        else:
            self.running = False
            self.btn.config(text="  🚀 INICIAR CÁMARA  ", bg="#00ffe1", fg="#0d0d1a")
            if self.cap:
                self.cap.release()
            self.canvas.delete("all")
            self.info_var.set("Estado: En espera...")

    def update_frame(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (720, 480))
            frame, face_count = self.face_det.detect(frame)
            frame, gestures = self.hand_det.detect(frame)

            # Overlay de info en el frame
            info = f"Rostros: {face_count}"
            if gestures:
                info += "  |  " + "  ".join(gestures)

            cv2.rectangle(frame, (0, 450), (720, 480), (13, 13, 26), -1)
            cv2.putText(frame, info, (10, 472),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 225), 2)

            # Convertir a ImageTk
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)

            self.canvas.imgtk = imgtk
            self.canvas.create_image(0, 0, anchor="nw", image=imgtk)

            # Actualizar label
            self.root.after(0, self.info_var.set,
                            f"✅ Rostros detectados: {face_count}  |  Gestos: {', '.join(gestures) if gestures else 'Ninguno'}")