"""Watchdog for RF-DETR-L training completion + auto-evaluation.

Polls the training run every 60s (default run name: rfdetr_l_512_v2). When:
  - Training PID dies unexpectedly -> log alert
  - Training reaches MAX_EPOCHS (metrics.csv has that many val rows) -> trigger evaluation
  - Training PID no longer found (finished cleanly) -> trigger evaluation
  - File mtime on metrics.csv > 30min stale -> log warning

After training is detected complete:
  1. Re-run Ultralytics val on checkpoint_best_ema.pth (fall back to last.ckpt)
  2. Run the two-model WBF evaluation through src/evaluation/eval_wbf_pycocotools.py

Windows-specific by design: liveness is checked with `tasklist` because it handles
console encoding far better than PowerShell under cp950. Paths come from the PCBDIR
environment variable (default: current directory) — set it to your project root.
"""
import io
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
# Force UTF-8 stdout for Windows cp950 compatibility
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

PROJECT = Path(os.environ.get("PCBDIR", "."))
RUN_NAME = os.environ.get("PCBRUN", "rfdetr_l_512_v2")
METRICS = PROJECT / "runs" / "rfdetr" / RUN_NAME / "metrics.csv"
LOG = PROJECT / "runs" / f"{RUN_NAME}.log"
TRAIN_PID = int(os.environ.get("PCBPID", "0"))
MAX_EPOCHS = int(os.environ.get("PCBEPOCHS", "30"))
STALE_THRESHOLD_MIN = 30  # log update older than this = warning
POLL_INTERVAL_S = 60  # check every 1 min

def get_train_pid_alive() -> tuple[bool, str]:
    """Check if training PID is still running via Windows tasklist (avoids PS encoding issues).

    Returns None (not False) when PCBPID is unset, so the caller falls back to
    epoch-count / log-staleness completion detection instead of a PID check.
    """
    if TRAIN_PID <= 0:
        return None, "PCBPID unset - PID liveness check skipped"
    try:
        # Use tasklist which handles encoding well
        out = subprocess.run(
            ["tasklist", "/fi", f"PID eq {TRAIN_PID}", "/fo", "csv", "/nh"],
            capture_output=True, text=True, timeout=10
        )
        if f"{TRAIN_PID}" in out.stdout and "python" in out.stdout.lower():
            return True, f"PID {TRAIN_PID} running"
        return False, f"PID {TRAIN_PID} not in tasklist (training ended?)"
    except Exception as e:
        return None, f"check error: {e}"

def get_metrics_count() -> int:
    """Count completed val epochs in metrics.csv."""
    if not METRICS.exists():
        return 0
    import csv
    with open(METRICS, encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        return sum(1 for r in rdr if r.get("val/mAP_50_95"))

def get_log_age_min() -> float:
    """Return age of log file in minutes (0 if file doesn't exist)."""
    if not LOG.exists():
        return 0.0
    mtime = LOG.stat().st_mtime
    return (time.time() - mtime) / 60

def log_status():
    n_epochs = get_metrics_count()
    alive, status = get_train_pid_alive()
    age = get_log_age_min()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(f"[{ts}] epochs={n_epochs}/{MAX_EPOCHS} | PID {TRAIN_PID}={'alive' if alive else 'DEAD'} ({status[:80]}) | log_age={age:.1f}min")
    return n_epochs, alive, age

def run_evaluation():
    """After training complete, run full evaluation pipeline."""
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE — STARTING EVALUATION")
    logger.info("=" * 60 + "\n")

    # 1. Check best checkpoint
    ckpt = PROJECT / "runs" / "rfdetr" / "rfdetr_l_512_v2" / "checkpoint_best_ema.pth"
    if not ckpt.exists():
        # Try last.ckpt
        ckpt = PROJECT / "runs" / "rfdetr" / "rfdetr_l_512_v2" / "last.ckpt"
    logger.info(f"Using checkpoint: {ckpt}")
    logger.info(f"  size: {ckpt.stat().st_size / 1e6:.1f} MB" if ckpt.exists() else "  NOT FOUND")

    # 2. Re-evaluate with Ultralytics val
    logger.info("\n--- Step 1: Ultralytics val on best_ema.pth ---")
    try:
        from ultralytics import YOLO
        m = YOLO(str(ckpt))
        r = m.val(data=str(PROJECT / "DsPCBSD+_aug" / ".resolved.yaml"),
                  imgsz=640, batch=32, device=0, name="rfdetr_l_512_v2_final_eval",
                  exist_ok=True, verbose=False)
        logger.info(f"  Final mAP@0.5:0.95 = {r.box.map:.4f}")
        logger.info(f"  Final mAP@0.5 = {r.box.map50:.4f}")
    except Exception as e:
        logger.info(f"  FAILED: {e}")

    # 3. WBF ensemble with baseline + this run
    logger.info("\n--- Step 2: WBF ensemble (baseline + RF-DETR-L) ---")
    try:
        subprocess.run([
            "python", str(PROJECT / "src" / "evaluation" / "eval_wbf_pycocotools.py"),
            "--weights", str(PROJECT / "runs" / "detect" / "yolo26x_baseline" / "weights" / "best.pt"),
            str(ckpt),
            "--name", "rfdetr_l_wbf_2model",
        ], check=False, cwd=str(PROJECT))
    except Exception as e:
        logger.info(f"  FAILED: {e}")

    # 4. Final figures are regenerated separately (src/parse_metrics.py + src/visualization/)
    logger.info("\n--- Step 3: report the final epoch numbers (parse_metrics.py metrics.csv) ---")

    logger.info("\n" + "=" * 60)
    logger.info(f"EVALUATION COMPLETE — Please review runs/rfdetr/{RUN_NAME}/")
    logger.info("=" * 60)

def main():
    logger.info(f"Watchdog started at {datetime.now()}")
    logger.info(f"Monitoring training PID {TRAIN_PID}")
    logger.info(f"Polling every {POLL_INTERVAL_S}s, stale threshold {STALE_THRESHOLD_MIN}min")
    logger.info("")

    last_epoch = 0
    stale_warned = False
    while True:
        n_epochs, alive, age = log_status()

        # Check if training reached MAX_EPOCHS
        if n_epochs >= MAX_EPOCHS:
            logger.info(f"\n[完成] Reached {n_epochs} epochs >= {MAX_EPOCHS}")
            run_evaluation()
            return 0

        # Check if PID died before reaching MAX_EPOCHS
        if alive is False:
            logger.info(f"\n[警告] Training PID {TRAIN_PID} died at epoch {n_epochs}/{MAX_EPOCHS}")
            logger.info(f"  Last log mtime age: {age:.1f} min")
            if n_epochs >= MAX_EPOCHS - 1:
                # If at 29+ epochs, training probably finished normally
                logger.info(f"  Assuming training finished at ep{n_epochs} (within 1 of MAX_EPOCHS)")
                run_evaluation()
                return 0
            else:
                logger.info(f"  WARNING: Training died early! Reached only ep{n_epochs}")
                logger.info(f"  Please check: tail -50 {LOG}")
                return 1

        # Check if log is stale (no new output for >30min)
        if age > STALE_THRESHOLD_MIN and not stale_warned:
            logger.info(f"  [!] log stale for {age:.0f} min. May be COCOeval deadlock (Windows-WDDM known issue)")
            stale_warned = True
        elif age < 2:
            stale_warned = False  # reset warning

        time.sleep(POLL_INTERVAL_S)

if __name__ == "__main__":
    sys.exit(main())
