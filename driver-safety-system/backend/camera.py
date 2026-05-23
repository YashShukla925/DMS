"""
camera.py
─────────
Manages real webcam feed (driver_webcam) + dummy driver simulations.
Each driver runs in its own background thread.
Violations are pushed to FastAPI via shared asyncio broadcast_queue.
"""

import asyncio
import base64
import os
import random
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from database import (get_all_drivers, insert_violation,
                      update_driver_status, get_driver)
from ml_inference import run_all, load_models

PHOTOS_DIR = os.path.join(os.path.dirname(__file__), "..", "photos")
os.makedirs(PHOTOS_DIR, exist_ok=True)

broadcast_queue: asyncio.Queue = None
_loop: asyncio.AbstractEventLoop = None
_started_threads: set = set()

CATEGORY_COLORS = {
    "smoking":     (0,   0,   255),
    "drinking":    (0,   165, 255),
    "yawning":     (0,   255, 255),
    "phone":       (255, 0,   0),
    "no_seatbelt": (128, 0,   255),
}


def save_screenshot(driver_id, frame, category):
    driver_dir = os.path.join(PHOTOS_DIR, driver_id)
    os.makedirs(driver_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = os.path.join(driver_dir, f"{category}_{ts}.jpg")
    cv2.imwrite(path, frame)
    return path


def frame_to_base64(frame):
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf).decode("utf-8")


def annotate_frame(frame, violations):
    out = frame.copy()
    y = 30
    for label, conf in violations:
        color = CATEGORY_COLORS.get(label, (255, 255, 255))
        cv2.rectangle(out, (8, y - 22), (310, y + 8), color, -1)
        cv2.putText(out, f"  {label.upper()}  {conf:.0%}", (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        y += 38
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(out, ts, (10, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
    return out


def push_violation(driver_id, category, confidence, photo_path, timestamp, violation_id, frame_b64):
    driver = get_driver(driver_id)
    payload = {
        "type":         "violation",
        "violation_id": violation_id,
        "driver_id":    driver_id,
        "driver_name":  driver["name"] if driver else driver_id,
        "vehicle":      driver["vehicle"] if driver else "",
        "category":     category,
        "confidence":   confidence,
        "photo_path":   photo_path,
        "timestamp":    timestamp,
        "frame_b64":    frame_b64,
    }
    if broadcast_queue and _loop:
        asyncio.run_coroutine_threadsafe(broadcast_queue.put(payload), _loop)


def webcam_loop(driver_id="driver_webcam", camera_index=0):
    print(f"[Webcam] Starting for {driver_id}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[Webcam] Could not open camera {camera_index}. Falling back to dummy.")
        dummy_driver_loop(driver_id)
        return

    last_viol_time = 0
    COOLDOWN = 8

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        violations = run_all(frame)
        annotated  = annotate_frame(frame, violations)
        now = time.time()

        if violations and (now - last_viol_time) > COOLDOWN:
            last_viol_time = now
            update_driver_status(driver_id, "violation")
            for category, confidence in violations:
                path = save_screenshot(driver_id, annotated, category)
                rel  = os.path.relpath(path, os.path.join(os.path.dirname(__file__), ".."))
                vid, ts = insert_violation(driver_id, category, confidence, rel)
                push_violation(driver_id, category, confidence, rel, ts, vid, frame_to_base64(annotated))
        elif not violations:
            update_driver_status(driver_id, "safe")

        time.sleep(0.1)

    cap.release()


def dummy_driver_loop(driver_id):
    print(f"[Sim] Starting dummy driver {driver_id}...")
    CATEGORIES = ["smoking", "drinking", "yawning", "phone", "no_seatbelt"]
    last_viol_time = 0
    cooldown = random.randint(10, 20)

    while True:
        time.sleep(2)
        now = time.time()

        if (now - last_viol_time) < cooldown:
            update_driver_status(driver_id, "safe")
            continue

        if random.random() > 0.25:
            update_driver_status(driver_id, "safe")
            continue

        last_viol_time = now
        cooldown = random.randint(10, 25)

        category   = random.choice(CATEGORIES)
        confidence = round(random.uniform(0.60, 0.97), 2)

        frame = _make_dummy_frame(driver_id, category)
        path  = save_screenshot(driver_id, frame, category)
        rel   = os.path.relpath(path, os.path.join(os.path.dirname(__file__), ".."))

        update_driver_status(driver_id, "violation")
        vid, ts = insert_violation(driver_id, category, confidence, rel)
        push_violation(driver_id, category, confidence, rel, ts, vid, frame_to_base64(frame))


def _make_dummy_frame(driver_id, category):
    color = CATEGORY_COLORS.get(category, (80, 80, 80))
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for i in range(360):
        alpha = 1 - i / 360 * 0.6
        frame[i] = [int(c * alpha) for c in color]
    cv2.putText(frame, driver_id.replace("_", " ").upper(), (20, 60),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"VIOLATION DETECTED", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 100), 2)
    cv2.putText(frame, category.upper(), (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts, (10, 345),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
    return frame


def start_driver_thread(driver_id: str):
    """Start monitoring thread for one driver (e.g. after fleet manager adds them)."""
    global _started_threads
    if driver_id in _started_threads:
        return
    d = get_driver(driver_id)
    if not d:
        return
    _started_threads.add(driver_id)
    if d.get("is_live"):
        t = threading.Thread(target=webcam_loop, args=(driver_id, 0), daemon=True)
    else:
        t = threading.Thread(target=dummy_driver_loop, args=(driver_id,), daemon=True)
    t.start()
    print(f"[Camera] Started thread for {driver_id}")


def start_all_cameras(loop, queue):
    global broadcast_queue, _loop, _started_threads
    broadcast_queue = queue
    _loop = loop
    _started_threads = set()

    load_models()

    for d in get_all_drivers():
        start_driver_thread(d["id"])

    print(f"[Camera] All driver threads started.")
