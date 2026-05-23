import re
import sqlite3
import os
from datetime import datetime

AVATAR_PALETTE = [
    "#E91E63", "#FF9800", "#9C27B0", "#00BCD4",
    "#4CAF50", "#3F51B5", "#FF5722", "#795548",
]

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


def _slugify_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:24]
    return f"driver_{slug}" if slug else "driver_new"


def create_driver(name, vehicle, route, driver_id=None, avatar_color=None, is_live=0):
    name = name.strip()
    vehicle = vehicle.strip()
    route = route.strip()
    if not name or not vehicle or not route:
        raise ValueError("Name, vehicle number, and route are required.")

    if not driver_id:
        driver_id = _slugify_id(name)
    else:
        driver_id = re.sub(r"[^a-zA-Z0-9_]", "", driver_id.strip())
        if not driver_id:
            raise ValueError("Invalid driver ID.")

    if not avatar_color:
        avatar_color = AVATAR_PALETTE[len(name) % len(AVATAR_PALETTE)]

    conn = get_connection()
    existing = conn.execute("SELECT id FROM drivers WHERE id=?", (driver_id,)).fetchone()
    if existing:
        base = driver_id
        n = 2
        while conn.execute("SELECT id FROM drivers WHERE id=?", (driver_id,)).fetchone():
            driver_id = f"{base}_{n}"
            n += 1

    conn.execute(
        """INSERT INTO drivers (id, name, vehicle, route, avatar_color, is_live, status)
           VALUES (?, ?, ?, ?, ?, ?, 'safe')""",
        (driver_id, name, vehicle, route, avatar_color, 1 if is_live else 0),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM drivers WHERE id=?", (driver_id,)).fetchone()
    conn.close()
    return dict(row)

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


def get_unacknowledged_count():
    conn = get_connection()
    row = conn.execute(
        "SELECT COUNT(*) FROM violations WHERE acknowledged=0"
    ).fetchone()
    conn.close()
    return row[0]


def get_leaderboard():
    """Safety score 0–100: 100 minus 12 points per violation (last 30 days)."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT d.id, d.name, d.vehicle, d.route, d.avatar_color, d.status,
               COUNT(v.id) AS violation_count,
               MAX(v.timestamp) AS last_violation
        FROM drivers d
        LEFT JOIN violations v ON d.id = v.driver_id
            AND v.timestamp >= datetime('now', '-30 days')
        GROUP BY d.id
        ORDER BY violation_count ASC, d.name ASC
    """).fetchall()
    conn.close()

    result = []
    for r in rows:
        count = r["violation_count"] or 0
        score = max(0, 100 - count * 12)
        if score >= 80:
            risk = "low"
        elif score >= 60:
            risk = "medium"
        else:
            risk = "high"
        result.append({
            "id": r["id"],
            "name": r["name"],
            "vehicle": r["vehicle"],
            "route": r["route"],
            "avatar_color": r["avatar_color"],
            "status": r["status"],
            "violation_count": count,
            "safety_score": score,
            "risk": risk,
            "last_violation": r["last_violation"],
        })
    result.sort(key=lambda x: (-x["safety_score"], x["name"]))
    return result


def get_fleet_summary():
    conn = get_connection()
    total_violations = conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
    today = conn.execute(
        "SELECT COUNT(*) FROM violations WHERE date(timestamp) = date('now')"
    ).fetchone()[0]
    unack = conn.execute(
        "SELECT COUNT(*) FROM violations WHERE acknowledged=0"
    ).fetchone()[0]
    conn.close()
    leaderboard = get_leaderboard()
    avg_score = round(sum(d["safety_score"] for d in leaderboard) / len(leaderboard)) if leaderboard else 100
    return {
        "total_violations": total_violations,
        "today": today,
        "unacknowledged": unack,
        "avg_safety_score": avg_score,
        "driver_count": len(leaderboard),
    }
