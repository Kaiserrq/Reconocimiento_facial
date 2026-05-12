import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import urllib.request
import os

MODEL_PATH = "face_detector.tflite"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

class FaceDetector:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            print("Descargando modelo de detección facial...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("Modelo descargado.")

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=0.6
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self.detector.detect(mp_image)
        count = 0

        if results.detections:
            count = len(results.detections)
            h, w, _ = frame.shape
            for detection in results.detections:
                bbox = detection.bounding_box
                x, y = bbox.origin_x, bbox.origin_y
                bw, bh = bbox.width, bbox.height
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 180), 2)
                score = int(detection.categories[0].score * 100)
                cv2.putText(frame, f'Rostro {score}%', (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)

        return frame, count