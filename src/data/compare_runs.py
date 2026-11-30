"""Compare per-class evaluation JSONs across runs.

Usage:
  python compare_runs.py eval_baseline_full eval_wiou_full eval_mpdiou_full
"""

import argparse
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
def load(name: str) -> dict:
    path = Path(f"runs/detect/{name}/per_class.json")
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))

def main() -> None:
    p = argparse.ArgumentParser(description="Compare per-class AP across eval runs")
    p.add_argument("names", nargs="+", help="eval run names (runs/detect/<name>/per_class.json)")
    args = p.parse_args()

    data = {n: load(n) for n in args.names}
    classes = list(next(iter(data.values()))["per_class"].keys())

    header = f"{'class':<8}" + "".join(f"{n:>12}" for n in args.names) + f"{'best':>12}"
    logger.info(header)
    logger.info("-" * len(header))

    for cls in classes:
        vals = [data[n]["per_class"][cls]["ap50_95"] for n in args.names]
        best_idx = max(range(len(vals)), key=lambda i: vals[i])
        best_name = args.names[best_idx]
        logger.info(f"{cls:<8}" + "".join(f"{v:>12.4f}" for v in vals) + f"{best_name:>12}")

    logger.info("-" * len(header))
    maps = [data[n]["map50_95"] for n in args.names]
    best_idx = max(range(len(maps)), key=lambda i: maps[i])
    logger.info(f"{'mAP50-95':<8}" + "".join(f"{v:>12.4f}" for v in maps) + f"{args.names[best_idx]:>12}")
    logger.info(f"{'mAP50':<8}" + "".join(f"{data[n]['map50']:>12.4f}" for n in args.names))
    logger.info(f"{'mAP75':<8}" + "".join(f"{data[n]['map75']:>12.4f}" for n in args.names))

if __name__ == "__main__":
    main()
