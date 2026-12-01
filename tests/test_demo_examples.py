"""`demo/` 的內建範例圖完整性閘門。

存在的理由是一個真實踩過的坑：倉根 `.gitignore` 用全域 `*.jpg` 把資料集隔在版本控制
之外，這條規則順手把 `demo/examples/` 那五張**互動 Demo 必要資產**也一起隔掉了——結果
`python demo/app.py` 起得來、Gradio 介面看得見，但五張內建範例全壞，而且沒有任何測試
或 CI 步驟會紅。`demo/app.py` 的 gallery 直接由 `provenance.json` 的檔名清單組成，所以
「清單宣稱有」與「倉裡真的有」之間一旦分岔，壞的是讀者點下去的第一個功能。

這一檔把那個分岔變成紅燈，並且順帶守住三件對外宣稱：授權是 CC BY 4.0、範例圖全來自
val、且逐張對六份訓練清單零命中。刻意不匯入 torch——CI 的這一步必須在 CPU-only 環境
跑得動。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "demo"
EXAMPLES_DIR = DEMO_DIR / "examples"
PROVENANCE_PATH = EXAMPLES_DIR / "provenance.json"


def _provenance() -> dict:
    return json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))


def test_provenance_manifest_is_present_and_attributed() -> None:
    doc = _provenance()
    assert doc["dataset"] == "DsPCBSD+", "來源資料集宣稱跑掉了"
    assert "CC BY 4.0" in doc["licence"], "範例圖的 CC BY 4.0 署名必須留在對帳紀錄裡"
    assert doc["held_out_proof"]["hits"] == 0, "訓練清單命中數不為零，範例圖不再是 held-out"


def test_every_example_is_from_the_val_split() -> None:
    examples = _provenance()["examples"]
    assert len(examples) == 5, f"內建範例應為 5 張，實得 {len(examples)}"
    off_split = [e["file_name"] for e in examples if e["split"] != "val"]
    assert not off_split, "上游沒有 test split，範例圖只能來自 val：" + ", ".join(off_split)


def test_example_images_are_actually_committed_and_match_their_hashes() -> None:
    missing: list[str] = []
    mismatched: list[str] = []
    for entry in _provenance()["examples"]:
        path = EXAMPLES_DIR / entry["file_name"]
        if not path.is_file():
            missing.append(entry["file_name"])
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry["sha256"] or len(raw) != entry["bytes"]:
            mismatched.append(
                f"{entry['file_name']}: sha {digest[:12]}≠{entry['sha256'][:12]}"
                f" / {len(raw)}≠{entry['bytes']} bytes"
            )
    assert not missing, (
        "`provenance.json` 列出的範例圖不在倉裡；最可能是倉根 `*.jpg` 把 `demo/examples/` "
        "一起隔掉了，需要 .gitignore 的反向豁免：" + ", ".join(missing)
    )
    assert not mismatched, "範例圖與對帳紀錄不符：" + "; ".join(mismatched)


def test_ground_truth_counts_are_self_consistent() -> None:
    bad = [
        e["file_name"]
        for e in _provenance()["examples"]
        if e["gt_boxes"] != len(e["gt"]) or not e["gt_classes"]
    ]
    assert not bad, "官方標註框數與逐框紀錄不一致：" + ", ".join(bad)
