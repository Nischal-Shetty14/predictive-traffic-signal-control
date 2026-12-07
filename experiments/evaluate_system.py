"""Summarize measured SQLite outputs; recorded footage cannot establish traffic reduction."""
import argparse
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.database.db_manager import DBManager
from src.utils.config import Config


class SystemEvaluator:
    def __init__(self, db_manager): self.db = db_manager

    def evaluate(self, session_id=None):
        rows = self.db.get_history(session_id=session_id)
        recommendations = self.db.get_recommendations(session_id=session_id)
        if not rows: return None
        df = pd.DataFrame(rows)
        waits = df["avg_wait_time"]
        return {"measurement_rows": len(df), "lanes_observed": int(df["lane_id"].nunique()),
                "average_wait_s": float(waits.mean()), "maximum_wait_s": float(df["max_wait_time"].max()),
                "average_queue_vehicles": float(df["queue_length"].mean()),
                "average_recommended_green_s": float(pd.DataFrame(recommendations)["green_duration_s"].mean()) if recommendations else None,
                "between_lane_wait_std_s": float(df.groupby("lane_id")["avg_wait_time"].mean().std(ddof=0))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", type=int, help="SQLite session to evaluate; default includes recorded sessions")
    parser.add_argument("--output", help="Optional CSV output path")
    args = parser.parse_args()
    cfg = Config("config.yaml")
    db = DBManager(cfg.get("database.url"))
    metrics = SystemEvaluator(db).evaluate(args.session_id)
    if metrics is None:
        print("No actual measurements found. Process a video first."); return
    print("Measured video analysis (not a real-world congestion evaluation)")
    for key, value in metrics.items(): print(f"{key}: {value}")
    if args.output: pd.DataFrame([metrics]).to_csv(args.output, index=False); print(f"Wrote {args.output}")
    print("Recorded footage cannot validate signal effects because recommendations were not applied to traffic.")


if __name__ == "__main__": main()
