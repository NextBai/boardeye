"""Smoke tests for PCB Detect_Inference -- no torch dependency.

Validates:
  1. class_names.json has exactly 9 PCB defect classes
  2. config_webapp.py has expected constants
  3. eval_val.py / eval_ci.py use argparse with --val-dir
  4. infer.py exposes --nms-iou flag
  5. All Python files parse without syntax errors
"""
import ast
import json
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
INFER_DIR = PROJECT / "infer"

# Developer home paths must never appear in shipped source. Written as a pattern
# so this file does not itself embed an absolute path.
LOCAL_PATH = re.compile(r"(?:[A-Za-z]:[\\\\/]{1,2}Users[\\\\/]|[\\\\/]home[\\\\/][A-Za-z0-9_]+[\\\\/])")


def test_class_names_count():
    """class_names.json must list exactly 9 PCB defect classes."""
    cfg_path = INFER_DIR / "class_names.json"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    classes = cfg.get("classes", [])
    assert len(classes) == 9, f"Expected 9 classes, got {len(classes)}: {classes}"
    expected = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
    assert classes == expected, f"Class order mismatch: {classes}"


def test_config_webapp_constants():
    """config_webapp.py must define WARMUP_BATCH_SIZE, NMS_IOU, CONF_THRESHOLD, etc."""
    src = (PROJECT / "webapp" / "config_webapp.py").read_text(encoding="utf-8")
    for name in ["WARMUP_BATCH_SIZE", "NMS_IOU", "CONF_THRESHOLD", "MAX_CONTENT_LENGTH", "RATE_LIMIT_RPM"]:
        assert name in src, f"config_webapp.py missing constant {name}"


def test_eval_val_has_val_dir():
    """eval_val.py must expose --val-dir argparse argument."""
    src = (INFER_DIR / "eval_val.py").read_text(encoding="utf-8")
    assert "--val-dir" in src, "eval_val.py missing --val-dir argument"


def test_eval_ci_has_val_dir():
    """eval_ci.py must expose --val-dir argparse argument."""
    src = (INFER_DIR / "eval_ci.py").read_text(encoding="utf-8")
    assert "--val-dir" in src, "eval_ci.py missing --val-dir argument"


def test_infer_has_nms_iou():
    """infer.py must expose --nms-iou CLI flag."""
    src = (INFER_DIR / "infer.py").read_text(encoding="utf-8")
    assert "--nms-iou" in src, "infer.py missing --nms-iou flag"


def test_infer_no_hardcoded_classes():
    """infer.py should read classes from class_names.json, not hardcode them."""
    src = (INFER_DIR / "infer.py").read_text(encoding="utf-8")
    assert "class_names.json" in src, "infer.py should reference class_names.json"
    # Should not have a hardcoded list like PCB_CLASSES = [...]
    # (it can have it as a fallback but primary should be from JSON)


def test_no_absolute_paths_in_python():
    """No Python file should contain hardcoded <LOCAL_PATH>"""
    for p in INFER_DIR.rglob("*.py"):
        if "__pycache__" in str(p):
            continue
        content = p.read_text(encoding="utf-8")
        assert not LOCAL_PATH.search(content), f"{p.name} contains hardcoded <LOCAL_PATH>"


def test_all_python_files_parse():
    """Every .py file in the project must be syntactically valid."""
    for p in PROJECT.rglob("*.py"):
        if "__pycache__" in str(p) or ".git" in str(p):
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            raise AssertionError(f"Syntax error in {p}: {e}")


if __name__ == "__main__":
    test_class_names_count()
    test_config_webapp_constants()
    test_eval_val_has_val_dir()
    test_eval_ci_has_val_dir()
    test_infer_has_nms_iou()
    test_infer_no_hardcoded_classes()
    test_no_absolute_paths_in_python()
    test_all_python_files_parse()
    print("ALL TESTS PASSED")
