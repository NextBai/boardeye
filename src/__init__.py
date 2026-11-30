"""CLI entrypoints for the PCB Detect pipeline.

Run any script from the repo root:
    python scripts/train.py --phase baseline --epochs 100
    python scripts/eval_perclass.py --weights runs/detect/yolo26x_baseline/weights/best.pt
    python scripts/compare_runs.py yolo26x_baseline yolo26x_baseline_768_10ep
    python scripts/augment.py --self-test
"""
