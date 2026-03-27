"""
ml_inference.py
───────────────
Plug your trained models here.
Set USE_DUMMY_MODELS = False and fill load_models() with your real model loading code.

VIOLATION CATEGORIES
  Multi-label classifier : smoking | drinking | yawning
  Object detection       : phone   | no_seatbelt
"""

import random
import numpy as np

# ── SET THIS TO False WHEN USING REAL MODELS ──────────────────────────────────
USE_DUMMY_MODELS = False

MULTILABEL_LABELS    = ["smoking", "drinking", "yawning"]
DETECTION_LABELS     = ["phone", "no_seatbelt"]
ALL_VIOLATION_LABELS = MULTILABEL_LABELS + DETECTION_LABELS

CONFIDENCE_THRESHOLD = 0.55

_multilabel_model = None
_detection_model  = None


def load_models():
    global _multilabel_model, _detection_model

    if USE_DUMMY_MODELS:
        print("[ML] DUMMY mode — no real models loaded.")
        return

    # ── Object Detection (YOLOv8) ──────────────────────────────────────────
    try:
        from ultralytics import YOLO
        import os
        model_path = os.path.join(os.path.dirname(__file__), "..", "your_models", "Cell_phone_PPE.pt")
        _detection_model = YOLO(model_path)
        print(f"[ML] YOLO model loaded: {model_path}")
    except Exception as e:
        print(f"[ML] Error loading YOLO model: {e}")

    # ── Multi-label Classifier (TFLite) ─────────────────────────────────────
    try:
        import tensorflow as tf
        model_path = os.path.join(os.path.dirname(__file__), "..", "your_models", "multi_label_v6.tflite")
        _multilabel_model = tf.lite.Interpreter(model_path=model_path)
        _multilabel_model.allocate_tensors()
        print(f"[ML] TFLite model loaded: {model_path}")
    except Exception as e:
        print(f"[ML] Error loading TFLite model: {e}")

    print("[ML] Real models initialization complete.")


def _preprocess_for_classifier(frame: np.ndarray) -> np.ndarray:
    """
    Preprocess OpenCV BGR frame for your multi-label classifier.
    Adjust size and normalization to match your model's expected input.
    """
    import cv2
    resized = cv2.resize(frame, (224, 224))
    rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    norm    = rgb.astype(np.float32) / 255.0
    return np.expand_dims(norm, axis=0)   # shape: (1, 224, 224, 3)


def run_multilabel(frame: np.ndarray) -> list:
    """
    Returns list of (label, confidence) for detected violations.
    frame: BGR numpy array from OpenCV
    """
    if USE_DUMMY_MODELS or _multilabel_model is None:
        return _dummy_inference(MULTILABEL_LABELS, max_hits=1)

    # ── TFLite Inference ─────────────────────────────────────────────────────
    try:
        inp = _preprocess_for_classifier(frame)
        input_details = _multilabel_model.get_input_details()
        output_details = _multilabel_model.get_output_details()
        
        _multilabel_model.set_tensor(input_details[0]['index'], inp)
        _multilabel_model.invoke()
        
        probs = _multilabel_model.get_tensor(output_details[0]['index'])[0]
        
        return [(MULTILABEL_LABELS[i], float(p)) 
                for i, p in enumerate(probs) 
                if p > CONFIDENCE_THRESHOLD and i < len(MULTILABEL_LABELS)]
    except Exception as e:
        print(f"[ML] Multi-label inference error: {e}")
        return []


def run_object_detection(frame: np.ndarray) -> list:
    """
    Returns list of (label, confidence) for detected objects/violations.
    frame: BGR numpy array from OpenCV
    """
    if USE_DUMMY_MODELS or _detection_model is None:
        return _dummy_inference(DETECTION_LABELS, max_hits=1)

    # ── YOLOv8 Inference ─────────────────────────────────────────────────────
    try:
        results = _detection_model(frame, verbose=False)
        detections = []
        for box in results[0].boxes:
            label_idx = int(box.cls)
            model_label = _detection_model.names[label_idx].lower()
            conf  = float(box.conf)
            
            if conf > CONFIDENCE_THRESHOLD:
                # Map model labels to project labels
                if "phone" in model_label or "cell" in model_label:
                    detections.append(("phone", conf))
                elif "seatbelt" in model_label or "belt" in model_label:
                    detections.append(("no_seatbelt", conf))
                elif model_label in DETECTION_LABELS:
                    detections.append((model_label, conf))
        return detections
    except Exception as e:
        print(f"[ML] Object detection inference error: {e}")
        return []


def run_all(frame: np.ndarray) -> list:
    """Run both models and return combined violation list."""
    return run_multilabel(frame) + run_object_detection(frame)


def _dummy_inference(labels: list, max_hits: int = 1) -> list:
    """Simulates sparse detection for demo. ~12% chance per call."""
    if random.random() > 0.12:
        return []
    chosen = random.sample(labels, k=min(max_hits, len(labels)))
    return [(label, round(random.uniform(0.60, 0.97), 2)) for label in chosen]
