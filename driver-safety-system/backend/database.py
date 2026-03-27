import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "safety.db")

def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS drivers (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            vehicle TEXT NOT NULL,
            route TEXT NOT NULL,
            status TEXT DEFAULT 'safe',
            avatar_color TEXT DEFAULT '#4CAF50',
            is_live INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_id TEXT NOT NULL,
            category TEXT NOT NULL,
            confidence REAL DEFAULT 0.0,
            photo_path TEXT,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
            acknowledged INTEGER DEFAULT 0,
            FOREIGN KEY (driver_id) REFERENCES drivers(id)
        )
    """)

    cursor.execute("SELECT COUNT(*) FROM drivers")
    count = cursor.fetchone()[0]
    if count == 0:
        dummy_drivers = [
            ("driver_001", "Rajesh Kumar",  "TN-09-AB-1234", "Delhi → Jaipur",    "#E91E63", 0),
            ("driver_002", "Amit Singh",    "MH-12-CD-5678", "Mumbai → Pune",     "#FF9800", 0),
            ("driver_003", "Suresh Yadav",  "UP-32-EF-9012", "Lucknow → Kanpur",  "#9C27B0", 0),
            ("driver_004", "Pradeep Verma", "GJ-01-GH-3456", "Ahmedabad → Surat", "#00BCD4", 0),
            ("driver_webcam", "Live Driver","DL-01-WC-0000", "Live Camera Feed",   "#4CAF50", 1),
        ]
        cursor.executemany(
            "INSERT INTO drivers (id, name, vehicle, route, avatar_color, is_live) VALUES (?,?,?,?,?,?)",
            dummy_drivers
        )

    conn.commit()
    conn.close()
    print("[DB] Initialized.")

def get_all_drivers():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM drivers").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_driver(driver_id):
    conn = get_connection()
    row = conn.execute("SELECT * FROM drivers WHERE id=?", (driver_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

def update_driver_status(driver_id, status):
    conn = get_connection()
    conn.execute("UPDATE drivers SET status=? WHERE id=?", (status, driver_id))
    conn.commit()
    conn.close()

def insert_violation(driver_id, category, confidence, photo_path=None):
    conn = get_connection()
    timestamp = datetime.now().isoformat()
    cur = conn.execute(
        "INSERT INTO violations (driver_id,category,confidence,photo_path,timestamp) VALUES (?,?,?,?,?)",
        (driver_id, category, confidence, photo_path, timestamp)
    )
    vid = cur.lastrowid
    conn.commit()
    conn.close()
    return vid, timestamp

def get_violations(driver_id=None, limit=50):
    conn = get_connection()
    if driver_id:
        rows = conn.execute("""
            SELECT v.*, d.name as driver_name, d.vehicle
            FROM violations v JOIN drivers d ON v.driver_id=d.id
            WHERE v.driver_id=? ORDER BY v.timestamp DESC LIMIT ?
        """, (driver_id, limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT v.*, d.name as driver_name, d.vehicle
            FROM violations v JOIN drivers d ON v.driver_id=d.id
            ORDER BY v.timestamp DESC LIMIT ?
        """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_violation_stats():
    conn = get_connection()
    categories = conn.execute(
        "SELECT category, COUNT(*) as count FROM violations GROUP BY category"
    ).fetchall()
    per_driver = conn.execute("""
        SELECT d.name, d.id, COUNT(v.id) as count
        FROM drivers d LEFT JOIN violations v ON d.id=v.driver_id
        GROUP BY d.id ORDER BY count DESC
    """).fetchall()
    trend = conn.execute("""
        SELECT strftime('%Y-%m-%d %H:00', timestamp) as hour, COUNT(*) as count
        FROM violations WHERE timestamp >= datetime('now','-7 days')
        GROUP BY hour ORDER BY hour
    """).fetchall()
    conn.close()
    return {
        "by_category": [dict(r) for r in categories],
        "by_driver":   [dict(r) for r in per_driver],
        "trend":       [dict(r) for r in trend],
    }

def acknowledge_violation(violation_id):
    conn = get_connection()
    conn.execute("UPDATE violations SET acknowledged=1 WHERE id=?", (violation_id,))
    conn.commit()
    conn.close()
