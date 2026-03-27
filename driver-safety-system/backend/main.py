"""
main.py  —  FastAPI Backend  |  Driver Safety Monitoring System
Run: uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import database as db
from camera import start_all_cameras

broadcast_queue: asyncio.Queue = asyncio.Queue()

@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    loop = asyncio.get_event_loop()
    start_all_cameras(loop, broadcast_queue)
    asyncio.create_task(ws_broadcaster())
    print("\n[API] ✅ Server ready!")
    print("[API] 🌐 Dashboard → http://localhost:8000\n")
    yield

app = FastAPI(title="Driver Safety Monitor", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = os.path.dirname(__file__)
FRONTEND_DIR = os.path.join(BASE, "..", "frontend")
PHOTOS_DIR   = os.path.join(BASE, "..", "photos")

if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
os.makedirs(PHOTOS_DIR, exist_ok=True)
app.mount("/photos", StaticFiles(directory=PHOTOS_DIR), name="photos")


# ── WebSocket Manager ─────────────────────────────────────────────────────────
class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, data: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_text(json.dumps(data))
            except:
                dead.append(ws)
        for ws in dead:
            self.active.remove(ws)

manager = ConnectionManager()

async def ws_broadcaster():
    while True:
        payload = await broadcast_queue.get()
        await manager.broadcast(payload)


# ── WebSocket Endpoint ────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    drivers = db.get_all_drivers()
    await ws.send_text(json.dumps({"type": "init", "drivers": drivers}))
    try:
        while True:
            data = await ws.receive_text()
            msg  = json.loads(data)
            if msg.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        manager.disconnect(ws)


# ── REST Endpoints ────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    index = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    return JSONResponse({"status": "Driver Safety Monitor API running", "docs": "/docs"})

@app.get("/api/drivers")
async def get_drivers():
    return db.get_all_drivers()

@app.get("/api/drivers/{driver_id}")
async def get_driver(driver_id: str):
    d = db.get_driver(driver_id)
    if not d:
        raise HTTPException(404, "Driver not found")
    return d

@app.get("/api/violations")
async def get_violations(driver_id: Optional[str] = None, limit: int = 50):
    return db.get_violations(driver_id=driver_id, limit=limit)

@app.get("/api/stats")
async def get_stats():
    return db.get_violation_stats()

class ViolationIn(BaseModel):
    driver_id:  str
    category:   str
    confidence: float = 0.9
    photo_path: Optional[str] = None

@app.post("/api/violations")
async def post_violation(body: ViolationIn):
    vid, ts = db.insert_violation(body.driver_id, body.category, body.confidence, body.photo_path)
    db.update_driver_status(body.driver_id, "violation")
    driver = db.get_driver(body.driver_id)
    payload = {
        "type": "violation",
        "violation_id": vid,
        "driver_id":    body.driver_id,
        "driver_name":  driver["name"] if driver else body.driver_id,
        "vehicle":      driver["vehicle"] if driver else "",
        "category":     body.category,
        "confidence":   body.confidence,
        "photo_path":   body.photo_path,
        "timestamp":    ts,
        "frame_b64":    None,
    }
    await broadcast_queue.put(payload)
    return {"status": "ok", "violation_id": vid, "timestamp": ts}

@app.post("/api/violations/{violation_id}/acknowledge")
async def acknowledge(violation_id: int):
    db.acknowledge_violation(violation_id)
    return {"status": "acknowledged"}

@app.get("/api/photos/{driver_id}")
async def list_photos(driver_id: str):
    d = os.path.join(PHOTOS_DIR, driver_id)
    if not os.path.exists(d):
        return []
    files = sorted(os.listdir(d), reverse=True)
    return [{"filename": f, "url": f"/photos/{driver_id}/{f}"} for f in files if f.endswith(".jpg")]
