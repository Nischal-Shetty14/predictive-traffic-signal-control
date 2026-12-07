"""Small SQLite repository for video sessions and measured pipeline outputs."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3


class DBManager:
    """Persists video processing sessions, camera config snapshots, detections, and lane metrics."""

    def __init__(self, db_url="sqlite:///data/traffic_data.db"):
        if db_url.startswith("sqlite:///"):
            self.path = Path(db_url[len("sqlite:///"):])
        else:
            self.path = Path(db_url)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def connect(self):
        con = sqlite3.connect(str(self.path), timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        if str(self.path) != ":memory:":
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _initialize(self):
        with self.connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS video_sessions (
                    id INTEGER PRIMARY KEY,
                    source TEXT NOT NULL,
                    started_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    fps REAL,
                    frame_width INTEGER,
                    frame_height INTEGER,
                    status TEXT DEFAULT 'processing',
                    camera_profile TEXT,
                    model_path TEXT,
                    config_snapshot TEXT
                );
                CREATE TABLE IF NOT EXISTS lane_statistics (
                    id INTEGER PRIMARY KEY,
                    session_id INTEGER NOT NULL REFERENCES video_sessions(id),
                    video_time_s REAL NOT NULL,
                    lane_id TEXT NOT NULL,
                    vehicle_count INTEGER NOT NULL,
                    car_count INTEGER NOT NULL,
                    motorcycle_count INTEGER NOT NULL,
                    bus_count INTEGER NOT NULL,
                    truck_count INTEGER NOT NULL,
                    bicycle_count INTEGER NOT NULL,
                    weighted_density REAL NOT NULL,
                    queue_length INTEGER NOT NULL,
                    stationary_count INTEGER NOT NULL,
                    avg_wait_time REAL NOT NULL,
                    max_wait_time REAL NOT NULL,
                    total_wait_time REAL NOT NULL,
                    traffic_condition TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS vehicle_detections (
                    id INTEGER PRIMARY KEY,
                    session_id INTEGER NOT NULL REFERENCES video_sessions(id),
                    video_time_s REAL NOT NULL,
                    tracking_id INTEGER,
                    lane_id TEXT,
                    vehicle_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    x1 REAL,
                    y1 REAL,
                    x2 REAL,
                    y2 REAL,
                    wait_time_s REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS signal_recommendations (
                    id INTEGER PRIMARY KEY,
                    session_id INTEGER NOT NULL REFERENCES video_sessions(id),
                    video_time_s REAL NOT NULL,
                    phase_id TEXT NOT NULL,
                    lanes TEXT NOT NULL,
                    priority_score REAL NOT NULL,
                    green_duration_s INTEGER NOT NULL,
                    starvation_warning INTEGER NOT NULL,
                    reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS twin_snapshots (
                    id INTEGER PRIMARY KEY,
                    session_id INTEGER NOT NULL REFERENCES video_sessions(id),
                    video_time_s REAL NOT NULL,
                    phase_id TEXT,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS legacy_twin_states (
                    id INTEGER PRIMARY KEY,
                    timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                    lane_id TEXT,
                    vehicle_count INTEGER,
                    queue_length INTEGER,
                    avg_wait_time REAL,
                    signal_state TEXT,
                    predicted_flow REAL
                );
                CREATE INDEX IF NOT EXISTS idx_lane_stats_session_time ON lane_statistics(session_id, video_time_s);
                CREATE INDEX IF NOT EXISTS idx_detections_session_time ON vehicle_detections(session_id, video_time_s);
                CREATE INDEX IF NOT EXISTS idx_recommendations_session_time ON signal_recommendations(session_id, video_time_s);
                """
            )
            existing_cols = {
                row["name"] for row in con.execute("PRAGMA table_info(video_sessions)").fetchall()
            }
            for col_name, col_type in (
                ("camera_profile", "TEXT"),
                ("model_path", "TEXT"),
                ("config_snapshot", "TEXT"),
            ):
                if col_name not in existing_cols:
                    con.execute(f"ALTER TABLE video_sessions ADD COLUMN {col_name} {col_type}")

    @staticmethod
    def _decode_session(row):
        data = dict(row)
        raw_snapshot = data.get("config_snapshot")
        if isinstance(raw_snapshot, str) and raw_snapshot:
            try:
                data["config_snapshot"] = json.loads(raw_snapshot)
            except json.JSONDecodeError:
                data["config_snapshot"] = None
        return data

    def create_session(
        self,
        source,
        fps,
        width,
        height,
        camera_profile=None,
        model_path=None,
        config_snapshot=None,
    ):
        snapshot_json = (
            json.dumps(config_snapshot)
            if isinstance(config_snapshot, (dict, list))
            else config_snapshot
        )
        with self.connect() as con:
            cur = con.execute(
                """
                INSERT INTO video_sessions(source, fps, frame_width, frame_height, camera_profile, model_path, config_snapshot)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (str(source), fps, width, height, camera_profile, model_path, snapshot_json),
            )
            return cur.lastrowid

    def get_sessions(self, limit=100):
        with self.connect() as con:
            rows = con.execute(
                """
                SELECT id, source, started_at, fps, frame_width, frame_height, status,
                       camera_profile, model_path, config_snapshot
                FROM video_sessions
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            )
            return [self._decode_session(row) for row in rows]

    def get_session(self, session_id):
        with self.connect() as con:
            row = con.execute(
                """
                SELECT id, source, started_at, fps, frame_width, frame_height, status,
                       camera_profile, model_path, config_snapshot
                FROM video_sessions
                WHERE id=?
                """,
                (int(session_id),),
            ).fetchone()
            return self._decode_session(row) if row else None

    def finish_session(self, session_id, status="complete", config_snapshot=None):
        with self.connect() as con:
            if config_snapshot is not None:
                snapshot_json = (
                    json.dumps(config_snapshot)
                    if isinstance(config_snapshot, (dict, list))
                    else config_snapshot
                )
                con.execute(
                    "UPDATE video_sessions SET status=?, config_snapshot=? WHERE id=?",
                    (status, snapshot_json, session_id),
                )
            else:
                con.execute("UPDATE video_sessions SET status=? WHERE id=?", (status, session_id))

    def save_frame(self, session_id, video_time_s, detections, lane_stats, recommendation=None, phase_id=None):
        with self.connect() as con:
            for det in detections:
                box = det["bounding_box"]
                con.execute(
                    """
                    INSERT INTO vehicle_detections(
                        session_id, video_time_s, tracking_id, lane_id, vehicle_type,
                        confidence, x1, y1, x2, y2, wait_time_s
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        video_time_s,
                        det.get("vehicle_id"),
                        det.get("lane_id"),
                        det["vehicle_type"],
                        det["confidence"],
                        *box,
                        float(det.get("wait_time_s", 0)),
                    ),
                )
            for lane, row in lane_stats.items():
                con.execute(
                    """
                    INSERT INTO lane_statistics(
                        session_id, video_time_s, lane_id, vehicle_count, car_count,
                        motorcycle_count, bus_count, truck_count, bicycle_count,
                        weighted_density, queue_length, stationary_count,
                        avg_wait_time, max_wait_time, total_wait_time, traffic_condition
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        video_time_s,
                        lane,
                        row["vehicle_count"],
                        row["car"],
                        row["motorcycle"],
                        row["bus"],
                        row["truck"],
                        row["bicycle"],
                        row["weighted_density"],
                        row["queue_length"],
                        row["stopped_vehicles"],
                        row["avg_wait_time"],
                        row["max_wait_time"],
                        row["total_wait_time"],
                        row["traffic_condition"],
                    ),
                )
            if recommendation:
                con.execute(
                    """
                    INSERT INTO signal_recommendations(
                        session_id, video_time_s, phase_id, lanes, priority_score,
                        green_duration_s, starvation_warning, reason
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        video_time_s,
                        recommendation["phase_id"],
                        json.dumps(recommendation["lanes"]),
                        recommendation["priority_score"],
                        recommendation["green_duration_s"],
                        int(recommendation["starvation_warning"]),
                        recommendation["reason"],
                    ),
                )
            con.execute(
                "INSERT INTO twin_snapshots(session_id, video_time_s, phase_id, payload) VALUES(?, ?, ?, ?)",
                (session_id, video_time_s, phase_id, json.dumps(lane_stats)),
            )

    def get_detection_summary(self, session_id):
        """Aggregate detection counts, distinct IDs, confidence stats, and lane assignment breakdown from SQLite."""
        with self.connect() as con:
            agg = con.execute(
                """
                SELECT COUNT(*) AS total_observations,
                       COUNT(DISTINCT tracking_id) AS distinct_tracking_ids,
                       SUM(CASE WHEN tracking_id IS NULL THEN 1 ELSE 0 END) AS untracked_observations,
                       SUM(CASE WHEN lane_id IS NOT NULL AND lane_id != 'unassigned' THEN 1 ELSE 0 END) AS assigned_observations,
                       SUM(CASE WHEN lane_id IS NULL OR lane_id = 'unassigned' THEN 1 ELSE 0 END) AS unassigned_observations,
                       MIN(confidence) AS min_confidence,
                       AVG(confidence) AS avg_confidence,
                       MAX(confidence) AS max_confidence
                FROM vehicle_detections
                WHERE session_id=?
                """,
                (int(session_id),),
            ).fetchone()
            class_rows = con.execute(
                "SELECT vehicle_type, COUNT(*) AS count FROM vehicle_detections WHERE session_id=? GROUP BY vehicle_type ORDER BY count DESC",
                (int(session_id),),
            ).fetchall()
            lane_rows = con.execute(
                "SELECT COALESCE(lane_id, 'unassigned') AS lane_id, COUNT(*) AS count FROM vehicle_detections WHERE session_id=? GROUP BY COALESCE(lane_id, 'unassigned') ORDER BY count DESC",
                (int(session_id),),
            ).fetchall()
        return {
            "total_observations": int(agg["total_observations"] or 0),
            "distinct_tracking_ids": int(agg["distinct_tracking_ids"] or 0),
            "untracked_observations": int(agg["untracked_observations"] or 0),
            "assigned_observations": int(agg["assigned_observations"] or 0),
            "unassigned_observations": int(agg["unassigned_observations"] or 0),
            "min_confidence": float(agg["min_confidence"]) if agg["min_confidence"] is not None else None,
            "avg_confidence": float(agg["avg_confidence"]) if agg["avg_confidence"] is not None else None,
            "max_confidence": float(agg["max_confidence"]) if agg["max_confidence"] is not None else None,
            "class_counts": {row["vehicle_type"]: int(row["count"]) for row in class_rows},
            "lane_assignment_counts": {row["lane_id"]: int(row["count"]) for row in lane_rows},
        }

    def get_detections(self, session_id, limit=10000):
        with self.connect() as con:
            return [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM vehicle_detections WHERE session_id=? ORDER BY video_time_s, id LIMIT ?",
                    (int(session_id), int(limit)),
                )
            ]

    def get_history(self, session_id=None, limit=10000):
        with self.connect() as con:
            if session_id is None:
                return [
                    dict(r)
                    for r in con.execute(
                        "SELECT s.source, ls.* FROM lane_statistics ls JOIN video_sessions s ON s.id=ls.session_id ORDER BY ls.id DESC LIMIT ?",
                        (limit,),
                    )
                ]
            return [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM lane_statistics WHERE session_id=? ORDER BY video_time_s, lane_id LIMIT ?",
                    (session_id, limit),
                )
            ]

    def get_recommendations(self, session_id=None, limit=10000):
        sql = "SELECT * FROM signal_recommendations"
        params = []
        if session_id is not None:
            sql += " WHERE session_id=?"
            params.append(session_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self.connect() as con:
            return [dict(r) for r in con.execute(sql, params)]

    def save_twin_snapshot(self, session_id, video_time_s, phase_id, payload):
        with self.connect() as con:
            con.execute(
                "INSERT INTO twin_snapshots(session_id, video_time_s, phase_id, payload) VALUES(?, ?, ?, ?)",
                (session_id, float(video_time_s), phase_id, json.dumps(payload)),
            )

    # Compatibility with the original twin manager.
    def save_digital_twin_state(self, state_entry):
        with self.connect() as con:
            con.execute(
                """
                INSERT INTO legacy_twin_states(timestamp, lane_id, vehicle_count, queue_length, avg_wait_time, signal_state, predicted_flow)
                VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(state_entry.get("timestamp", state_entry.get("video_time_s", 0.0))),
                    state_entry.get("lane_id"),
                    state_entry.get("vehicle_count"),
                    state_entry.get("queue_length"),
                    state_entry.get("avg_wait_time"),
                    state_entry.get("signal_state"),
                    state_entry.get("predicted_flow"),
                ),
            )

    def get_digital_twin_history(self, lane_id, limit=100):
        with self.connect() as con:
            return [
                dict(row)
                for row in con.execute(
                    "SELECT * FROM legacy_twin_states WHERE lane_id=? ORDER BY id DESC LIMIT ?",
                    (lane_id, limit),
                )
            ]

    def log_emergency_event(self, lane_id, vehicle_type, action):
        return None
