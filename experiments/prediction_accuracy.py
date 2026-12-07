"""Measure rolling-average baseline error against stored video measurements."""
import sys
from pathlib import Path
import argparse
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.database.db_manager import DBManager
from src.utils.config import Config


def evaluate_baseline(rows, window=5):
    """One-step-ahead MAE using only earlier observed weighted-density values."""
    if not rows: return None
    df = pd.DataFrame(rows).sort_values(["session_id", "lane_id", "video_time_s"])
    errors = []
    for _, group in df.groupby(["session_id", "lane_id"]):
        values = group["weighted_density"].astype(float).tolist()
        for index in range(1, len(values)):
            history = values[max(0, index - window):index]
            errors.append(abs(values[index] - sum(history) / len(history)))
    return {"evaluated_predictions": len(errors), "mae_weighted_density": sum(errors) / len(errors)} if errors else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-id", type=int)
    args = parser.parse_args()
    db = DBManager(Config("config.yaml").get("database.url"))
    if args.session_id:
        rows = db.get_history(args.session_id)
    else:
        rows = db.get_history()
    result = evaluate_baseline(rows)
    if result is None: print("Not enough stored video measurements to evaluate the baseline.")
    else:
        print("Baseline: previous-window rolling average (weighted density)")
        for key, value in result.items(): print(f"{key}: {value}")
        print("This retrospective metric is a simple baseline check, not a trained-model claim.")


if __name__ == "__main__": main()
