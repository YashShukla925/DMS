# 🚛 FleetGuard — Driver Safety Monitoring System

Real-time fleet driver violation detection with live WebSocket alerts and analytics dashboard.

---

## 📁 Project Structure

```
driver-safety-system/
├── backend/
│   ├── main.py           # FastAPI server (REST + WebSocket)
│   ├── database.py       # SQLite — drivers & violations
│   ├── camera.py         # Webcam thread + dummy driver simulation
│   └── ml_inference.py   # ← Plug YOUR models here
├── frontend/
│   └── index.html        # Full dashboard (single file, no build needed)
├── photos/               # Auto-created. Violation screenshots saved here.
├── your_models/          # Drop your .pt / .h5 / .pkl files here
├── safety.db             # Auto-created SQLite database
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the server
```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Open the Dashboard
```
http://localhost:8000
```

That's it! Dummy drivers start generating violations automatically.

---

## 🤖 Plugging In Your Real Models

Open `backend/ml_inference.py` and make two changes:

**Step 1** — Disable dummy mode:
```python
USE_DUMMY_MODELS = False
```

**Step 2** — Load your models in `load_models()`:
```python
def load_models():
    global _detection_model, _multilabel_model

    # YOLOv8 for phone / seatbelt detection
    from ultralytics import YOLO
    _detection_model = YOLO("../your_models/seatbelt_phone_best.pt")

    # PyTorch multi-label for smoking/drinking/yawning
    import torch
    _multilabel_model = torch.load("../your_models/multilabel_best.pt", map_location="cpu")
    _multilabel_model.eval()
```

**Step 3** — Fill in the inference functions:
```python
def run_multilabel(frame):
    inp = torch.tensor(_preprocess_for_classifier(frame)).permute(0,3,1,2)
    with torch.no_grad():
        probs = torch.sigmoid(_multilabel_model(inp)).squeeze().tolist()
    return [(MULTILABEL_LABELS[i], float(p))
            for i, p in enumerate(probs) if p > CONFIDENCE_THRESHOLD]

def run_object_detection(frame):
    results = _detection_model(frame, verbose=False)
    return [(det_model.names[int(b.cls)], float(b.conf))
            for b in results[0].boxes
            if float(b.conf) > CONFIDENCE_THRESHOLD]
```

---

## 🌐 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/drivers` | All drivers + current status |
| GET | `/api/drivers/{id}` | Single driver info |
| GET | `/api/violations` | Recent violations (add `?driver_id=X`) |
| POST | `/api/violations` | Inject violation manually (for testing) |
| POST | `/api/violations/{id}/acknowledge` | Mark as acknowledged |
| GET | `/api/stats` | Chart data — by category, driver, trend |
| GET | `/api/photos/{driver_id}` | List screenshots for a driver |
| WS  | `/ws` | WebSocket live violation stream |

### Manual Violation Test (Postman / curl):
```bash
curl -X POST http://localhost:8000/api/violations \
  -H "Content-Type: application/json" \
  -d '{"driver_id":"driver_001","category":"smoking","confidence":0.91}'
```

---

## 📡 WebSocket Events

**Server → Client (violation)**
```json
{
  "type": "violation",
  "violation_id": 42,
  "driver_id": "driver_002",
  "driver_name": "Amit Singh",
  "vehicle": "MH-12-CD-5678",
  "category": "smoking",
  "confidence": 0.87,
  "photo_path": "photos/driver_002/smoking_20240101_120000.jpg",
  "timestamp": "2024-01-01T12:00:00",
  "frame_b64": "<base64 jpeg or null>"
}
```

---

## 🏷️ Violation Categories

| Model | Categories |
|-------|-----------|
| Multi-label classifier | `smoking` · `drinking` · `yawning` |
| Object detection | `phone` · `no_seatbelt` |

---

## 🖥️ Dashboard Features

- **Overview Tab** — Driver grid with live safe/violation status, KPI strip
- **Alerts Feed** — Real-time scrolling violation log with screenshots
- **Analytics Tab** — Category donut chart, per-driver bar chart, 7-day trend line
- **Driver Profile** — Click any driver card to see their violation history + screenshots
- **Live Popups** — Auto-dismiss alert popups with violation screenshot thumbnail

---

## 🎓 College Presentation Tips

1. Start the server before presenting
2. Show the Dashboard loading → drivers appear
3. Wait for first dummy violation popup to appear naturally
4. Click a driver card → show profile with photo history
5. Switch to Analytics → show the charts
6. Use curl/Postman to inject a manual violation live on stage
7. Explain the ML inference module and how to swap in real models
