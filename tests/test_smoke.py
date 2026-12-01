"""Smoke tests for PCB Detect — no torch dependency.

Validates:
  1. class_names.json has exactly 9 PCB defect classes
  2. eval_rfdetr_pth.py exposes argparse with expected arguments
  3. inference/infer/infer.py exposes argparse with expected arguments
"""
import ast
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def test_class_names_count():
    """class_names.json must list exactly 9 PCB defect classes."""
    cfg_path = PROJECT / "inference" / "infer" / "class_names.json"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    classes = cfg.get("classes", [])
    assert len(classes) == 9, f"Expected 9 classes, got {len(classes)}: {classes}"
    expected = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
    assert classes == expected, f"Class order mismatch: {classes}"


def test_class_names_descriptions():
    """class_names.json must include descriptions for all 9 classes."""
    cfg_path = PROJECT / "inference" / "infer" / "class_names.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    descs = cfg.get("class_descriptions", {})
    for cls in cfg["classes"]:
        assert cls in descs, f"Missing description for class '{cls}'"


def test_eval_rfdetr_pth_has_argparse():
    """eval_rfdetr_pth.py must define argparse with add_argument calls."""
    src = (PROJECT / "src" / "evaluation" / "eval_rfdetr_pth.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    has_add_argument = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "add_argument":
                has_add_argument = True
                break
            if isinstance(func, ast.Name) and func.id == "add_argument":
                has_add_argument = True
                break
    assert has_add_argument, "eval_rfdetr_pth.py must use argparse.add_argument"


def test_infer_has_argparse():
    """inference/infer/infer.py must define argparse with add_argument calls."""
    src = (PROJECT / "inference" / "infer" / "infer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    has_add_argument = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "add_argument":
                has_add_argument = True
                break
    assert has_add_argument, "inference/infer/infer.py must use argparse.add_argument"


def test_inference_ships_exactly_one_tree():
    """Guard: the inference deliverable exists once, under `inference/infer/`.

    The repository used to carry a second, drifted copy of this CLI at the repo
    root (`infer/`), so the docs had to explain which one to trust, and four
    same-path files had already diverged (README/class_names/infer.py/requirements).
    This check makes a re-appearance fail CI instead of a reader's reproducibility run.
    """
    assert not (PROJECT / "infer").exists(), "repo-root infer/ was merged into inference/infer/"
    for name in ("infer.py", "class_names.json", "eval_500.py", "eval_val.py", "eval_ci.py"):
        hits = sorted(p.relative_to(PROJECT).as_posix() for p in PROJECT.rglob(name)
                      if ".git" not in p.parts and "__pycache__" not in p.parts
                      and ".pytest_cache" not in p.parts)
        assert hits == [f"inference/infer/{name}"], f"{name} 出現多份：{hits}"

def test_train_rfdetr_has_cli_flags():
    """train_rfdetr.py must expose --epochs, --batch, --lr, --resume."""
    src = (PROJECT / "src" / "training" / "train_rfdetr.py").read_text(encoding="utf-8")
    for flag in ["--epochs", "--batch", "--lr", "--resume"]:
        assert flag in src, f"train_rfdetr.py missing {flag}"


def test_train_py_has_cli_flags():
    """train.py must expose --epochs, --batch, --lr."""
    src = (PROJECT / "src" / "training" / "train.py").read_text(encoding="utf-8")
    for flag in ["--epochs", "--batch", "--lr"]:
        assert flag in src, f"train.py missing {flag}"


def test_no_coding_agent_files():
    """發布閘：倉裡不得有任何 Coding Agent 設定檔或代理產物。

    這類檔案描述的是開發者怎麼使用編碼代理，不屬於研究交付物；而且一旦進
    公開倉，清除就得改寫歷史＋force-push，已合併 PR 的 `refs/pull/N/head`
    仍會在服務端留一份可取回的物件。因此用路徑規則在前緣就擋掉，不看內容。
    """
    skip = {".git", "__pycache__", ".pytest_cache", ".venv", "venv",
             ".mypy_cache", ".ruff_cache", "node_modules"}
    agent_dirs = {
        ".claude", ".qoder", ".cursor", ".windsurf", ".aider", ".continue",
        ".augment", ".kiro", ".zed", ".opencode", ".codex", ".superpowers",
    }
    agent_dir_paths = {"docs/superpowers"}
    agent_files = {
        "CLAUDE.md", "AGENTS.md", "GEMINI.md", "QODER.md", "CURSOR.md",
        ".cursorrules", ".windsurfrules", ".clinerules", ".aider.conf.yml",
        ".mcp.json", "copilot-instructions.md",
    }
    hits = []
    for p in PROJECT.rglob("*"):
        if not p.is_file():
            continue
        parts = p.relative_to(PROJECT).parts
        if skip & set(parts):
            continue
        if agent_dirs & set(parts) or "/".join(parts[:2]) in agent_dir_paths:
            hits.append(p.relative_to(PROJECT).as_posix())
        elif p.name in agent_files:
            hits.append(p.relative_to(PROJECT).as_posix())
    assert not hits, (
        "發現 Coding Agent 檔案，本倉發布閘禁止隨倉發布：\n  " + "\n  ".join(sorted(hits))
    )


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
    test_class_names_descriptions()
    test_eval_rfdetr_pth_has_argparse()
    test_infer_has_argparse()
    test_inference_ships_exactly_one_tree()
    test_train_rfdetr_has_cli_flags()
    test_train_py_has_cli_flags()
    test_all_python_files_parse()
    print("ALL TESTS PASSED")
