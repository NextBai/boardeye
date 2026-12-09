"""Regression tests for the YOLO-to-COCO conversion helpers.

`src/data/yolo2coco.py` produces the COCO annotations used by the evaluation
and training entry points, but its pure conversion helpers had no direct tests.
"""
from __future__ import annotations

from pathlib import Path

from src.data.yolo2coco import (
    NAMES,
    _build_coco,
    _get_image_size,
    _read_yolo,
    _yolo_to_coco,
)


def test_read_yolo_parses_valid_rows_and_skips_malformed(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    label.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "3 0.1 0.2 0.3 0.4\n"
        "bad row\n"
        "7 0.1 0.2\n",
        encoding="utf-8",
    )

    assert _read_yolo(label) == [
        (0, 0.5, 0.5, 0.2, 0.2),
        (3, 0.1, 0.2, 0.3, 0.4),
    ]


def test_read_yolo_missing_file_is_empty(tmp_path: Path) -> None:
    assert _read_yolo(tmp_path / "missing.txt") == []


def test_yolo_to_coco_converts_center_xywh_to_top_left_xywh() -> None:
    ann = _yolo_to_coco((0, 0.5, 0.5, 0.2, 0.2), img_w=100, img_h=200)

    assert ann["bbox"] == [40.0, 80.0, 20.0, 40.0]
    assert ann["area"] == 800.0
    assert ann["category_id"] == 0
    assert ann["iscrowd"] == 0


def test_yolo_to_coco_clamps_box_to_image_bounds() -> None:
    ann = _yolo_to_coco((8, 0.95, 0.5, 0.2, 0.2), img_w=100, img_h=100)

    assert ann["bbox"] == [85.0, 40.0, 15.0, 20.0]
    assert ann["area"] == 300.0


def test_get_image_size_falls_back_for_missing_file(tmp_path: Path) -> None:
    assert _get_image_size(tmp_path / "missing.jpg") == (226, 226)


def test_build_coco_has_contiguous_categories_and_metadata() -> None:
    coco = _build_coco([], [], {})

    assert [c["id"] for c in coco["categories"]] == list(range(len(NAMES)))
    assert [c["name"] for c in coco["categories"]] == NAMES
    assert coco["images"] == []
    assert coco["annotations"] == []
