import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import urllib.request

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

GESTURES = {
    (False, False, False, False, False): "Puño ✊",
    (False, True,  True,  True,  True):  "Mano abierta 🖐",
    (False, True,  False, False, False): "Índice ☝",
    (False, True,  True,  False, False): "Dos dedos ✌",
    (True,  False, False, False, False): "Pulgar 👍",
    (False, False, False, False, True):  "Meñique 🤙",
}

TIP_IDS = [4, 8, 12, 16, 20]

class HandDetector:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            print("Descargando modelo de manos...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("Modelo descargado.")

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def fingers_up(self, lm_list):
        fingers = []
        fingers.append(lm_list[TIP_IDS[0]].x < lm_list[TIP_IDS[0] - 1].x)
        for i in range(1, 5):
            fingers.append(lm_list[TIP_IDS[i]].y < lm_list[TIP_IDS[i] - 2].y)
        return fingers

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.detector.detect(mp_image)
        gesture_texts = []

        if results.hand_landmarks:
            for hand_lms in results.hand_landmarks:
                h, w, _ = frame.shape

                # Dibujar puntos
                for lm in hand_lms:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (255, 100, 0), -1)

                # Dibujar conexiones
                connections = [
                    (0,1),(1,2),(2,3),(3,4),
                    (0,5),(5,6),(6,7),(7,8),
                    (0,9),(9,10),(10,11),(11,12),
                    (0,13),(13,14),(14,15),(15,16),
                    (0,17),(17,18),(18,19),(19,20),
                    (5,9),(9,13),(13,17)
                ]
                for a, b in connections:
                    ax, ay = int(hand_lms[a].x * w), int(hand_lms[a].y * h)
                    bx, by = int(hand_lms[b].x * w), int(hand_lms[b].y * h)
                    cv2.line(frame, (ax, ay), (bx, by), (255, 200, 0), 2)

                fingers = tuple(self.fingers_up(hand_lms))
                gesture = GESTURES.get(fingers, "Gesto detectado 🤚")
                gesture_texts.append(gesture)

        return frame, gesture_texts