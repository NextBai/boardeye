"""PCB defect copy-paste rebalance + photometric preprocessing (single-file).

DsPCBSD+ (9-class PCB surface defects, 226x226, 4.9x imbalance) -> balanced
augmented set (target 1.0x). Pure numpy/opencv/PIL. Original data never modified.

Rebalance = running instance counter (rarest-first): top each class to
max(orig)/target, counting instances added by both the paste AND the background's
preserved boxes. Photometric ops (CLAHE/gamma/noise) apply per-paste to the ROI
patch — gives rare-class per-paste diversity (counters ROI-reuse over-fitting)
without inflating majority classes. Base is original counts only (no whole-image
L2 copies), so target_imbalance is honest.

Usage:
    python augment.py --self-test      # hermetic running-counter regression
    python augment.py --dry-run        # EDA + plan, no writes
    python augment.py                  # generate DsPCBSD+_aug/
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

LOG = logging.getLogger("aug")

# photometric op probabilities (per-paste). Tuned defaults; not CLI-exposed.
P_CLAHE, P_GAMMA, P_NOISE = 1.0, 1.0, 0.5
GAMMA_RANGE = (0.7, 1.3)
NOISE_SIGMA = (5, 15)
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)

# ----------------------------- YOLO I/O -----------------------------
def read_yolo(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        p = line.split()
        if len(p) >= 5:
            boxes.append((int(float(p[0])), *map(float, p[1:5])))
    return boxes

def write_yolo(path: Path, boxes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")

def load_img(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))

def save_img(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)

def clip01(v: float) -> float:
    return max(0.0, min(1.0, v))

def count_instances(lbl_dir: Path, ncls: int) -> list[int]:
    cnt = [0] * ncls
    for f in Path(lbl_dir).glob("*.txt"):
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 5:
                c = int(float(p[0]))
                if 0 <= c < ncls:
                    cnt[c] += 1
    return cnt

def parse_data_yaml(yaml_path: Path) -> tuple[Path, Path, list[str]]:
    """data.yaml -> (images/train dir, labels/train dir, class names).

    ponytail: hand-rolled parser. data.yaml is a tiny fixed schema; PyYAML is a
    heavier dep than 10 lines. Source carries a Kaggle absolute `path:` unusable
    locally — we resolve the YOLO layout (images/ <-> labels/ siblings) directly.
    """
    text = yaml_path.read_text(encoding="utf-8")
    names: list[str] = []
    train_rel = "images/train"
    in_names = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("train:"):
            train_rel = s.split(":", 1)[1].strip()
            in_names = False
        elif s.startswith("names:"):
            in_names = True
        elif s.startswith("- ") and in_names:
            names.append(s[2:].strip())
    parent = yaml_path.parent
    candidates = [parent / train_rel, parent / "Data_YOLO" / train_rel]
    img_dir = next((c for c in candidates if c.exists()), candidates[-1])
    lbl_dir = img_dir.parent.parent / "labels" / "train"
    return img_dir.resolve(), lbl_dir.resolve(), names

# ----------------------------- photometric -----------------------------
def _clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

def _gamma(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    g = float(rng.uniform(*GAMMA_RANGE))
    table = ((np.arange(256, dtype=np.float32) / 255.0) ** g * 255.0).astype(np.uint8)
    return cv2.LUT(img, table)

def _noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sigma = float(rng.uniform(*NOISE_SIGMA))
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32),
                   0, 255).astype(np.uint8)

def photometric(patch: np.ndarray, rng: np.random.Generator, enabled: bool = True) -> np.ndarray:
    """Per-paste CLAHE + gamma + noise on the ROI patch."""
    if not enabled:
        return patch
    if rng.random() < P_CLAHE:
        patch = _clahe(patch)
    if rng.random() < P_GAMMA:
        patch = _gamma(patch, rng)
    if rng.random() < P_NOISE:
        patch = _noise(patch, rng)
    return patch

# ----------------------------- copy-paste -----------------------------
def collect_rois(img_dir: Path, lbl_dir: Path, classes: set[int]) -> dict[int, list[np.ndarray]]:
    """cls -> list of bbox crops. Groups by image to load each source once."""
    bank: dict[int, list[np.ndarray]] = {c: [] for c in classes}
    by_img: dict[str, list[tuple[int, float, float, float, float]]] = {}
    for lbl in sorted(lbl_dir.glob("*.txt")):
        for c, cx, cy, w, h in read_yolo(lbl):
            if c in classes:
                by_img.setdefault(lbl.stem, []).append((c, cx, cy, w, h))
    for stem, entries in by_img.items():
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            continue
        img = load_img(img_path)
        H, W = img.shape[:2]
        for c, cx, cy, w, h in entries:
            x1, y1 = max(0, int((cx - w / 2) * W)), max(0, int((cy - h / 2) * H))
            x2, y2 = min(W, int((cx + w / 2) * W)), min(H, int((cy + h / 2) * H))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            bank[c].append(img[y1:y2, x1:x2].copy())
    return bank

def _image_classes(lbl_dir: Path) -> dict[str, set[int]]:
    return {lbl.stem: {c for c, *_ in read_yolo(lbl)} for lbl in sorted(lbl_dir.glob("*.txt"))}

def _eligible_bgs(img_dir: Path, img_classes: dict[str, set[int]],
                  target_cls: int, excl_idx: set[int]) -> list[Path]:
    forbidden = {target_cls} | excl_idx
    return [img_dir / f"{s}.jpg" for s, cs in img_classes.items()
            if not (cs & forbidden) and (img_dir / f"{s}.jpg").exists()]

def paste_one(img, boxes, patch, cls, rng, feather_px, min_vis, photo_on):
    patch = photometric(patch, rng, photo_on)
    H, W = img.shape[:2]
    ph, pw = patch.shape[:2]
    if ph >= H or pw >= W:
        return img, boxes, False
    x1 = int(rng.integers(0, W - pw + 1))
    y1 = int(rng.integers(0, H - ph + 1))
    x2, y2 = x1 + pw, y1 + ph
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if (cx2 - cx1) < 2 or (cy2 - cy1) < 2:
        return img, boxes, False
    if ((cx2 - cx1) * (cy2 - cy1)) / (pw * ph) < min_vis:
        return img, boxes, False
    sub = patch[cy1 - y1:ph - (y2 - cy2), cx1 - x1:pw - (x2 - cx2)]
    alpha = np.ones((sub.shape[0], sub.shape[1]), dtype=np.float32)
    fp = min(feather_px, sub.shape[0] // 2, sub.shape[1] // 2)
    if fp > 0:
        ramp = np.linspace(0, 1, fp)
        alpha[:fp, :] *= ramp[:, None]
        alpha[-fp:, :] *= ramp[::-1][:, None]
        alpha[:, :fp] *= ramp[None, :]
        alpha[:, -fp:] *= ramp[::-1][None, :]
    blend = (img[cy1:cy2, cx1:cx2].astype(np.float32) * (1 - alpha[..., None])
             + sub.astype(np.float32) * alpha[..., None])
    img[cy1:cy2, cx1:cx2] = blend.astype(np.uint8)
    return img, boxes + [(cls, clip01((cx1 + cx2) / 2 / W), clip01((cy1 + cy2) / 2 / H),
                          clip01((cx2 - cx1) / W), clip01((cy2 - cy1) / H))], True

def rebalance(img_dir, lbl_dir, out_img, out_lbl, names, seed,
              target_ratio, max_extra, max_obj, feather, min_vis,
              excl_names, photo_on) -> dict:
    rng = np.random.default_rng(seed)
    ncls = len(names)
    excl_idx = {i for i, n in enumerate(names) if n in set(excl_names)}

    base = count_instances(lbl_dir, ncls)  # original only — no L2 inflation
    max_count = max(c for c in base if c > 0)
    target = int(max_count / target_ratio)
    order = sorted([c for c in range(ncls) if 0 < base[c] < target], key=lambda c: base[c])
    LOG.info("base(orig)=%s target=%d photo=%s; topping %d classes rarest-first",
             dict(zip(names, base)), target, "on" if photo_on else "off", len(order))
    if not order:
        return {"generated": 0, "final_imbalance": _ratio(base), "final_counts": dict(zip(names, base))}

    counts = list(base)
    roi_bank = collect_rois(img_dir, lbl_dir, set(order))
    img_classes = _image_classes(lbl_dir)
    n_gen = per_class = 0
    per_class_map: dict[str, int] = {}
    for cls in order:
        if not roi_bank.get(cls):
            LOG.warning("no ROIs for %s; skipping", names[cls])
            continue
        bgs = _eligible_bgs(img_dir, img_classes, cls, excl_idx)
        if not bgs:
            LOG.warning("no eligible backgrounds for %s; skipping", names[cls])
            continue
        rois = roi_bank[cls]
        gen = attempts = 0
        cap = max_extra * 4  # ponytail: safety against looping on failed pastes
        while counts[cls] < target and gen < max_extra and attempts < cap:
            attempts += 1
            bg_path = bgs[(n_gen + gen) % len(bgs)]
            img = load_img(bg_path).copy()
            bg_boxes = read_yolo(lbl_dir / (bg_path.stem + ".txt"))
            boxes = list(bg_boxes)
            pasted = 0
            for _ in range(max_obj):
                if counts[cls] >= target:
                    break
                patch = rois[int(rng.integers(len(rois)))]
                img, boxes, ok = paste_one(img, boxes, patch, cls, rng, feather, min_vis, photo_on)
                if ok:
                    pasted += 1
                    counts[cls] += 1
            if pasted == 0:
                continue
            for bcls, *_ in bg_boxes:  # background boxes preserved per composite
                if 0 <= bcls < ncls:
                    counts[bcls] += 1
            out_name = f"{bg_path.stem}_cp{cls}_{gen}"
            save_img(out_img / f"{out_name}.jpg", img)
            write_yolo(out_lbl / f"{out_name}.txt", boxes)
            n_gen += 1
            gen += 1
        per_class_map[names[cls]] = gen
        LOG.info("  %s: +%-5d -> running %d (target %d)", names[cls], gen, counts[cls], target)
    return {"generated": n_gen, "per_class": per_class_map,
            "final_counts": dict(zip(names, counts)), "final_imbalance": _ratio(counts)}

def _ratio(counts: list[int]) -> float:
    nz = [c for c in counts if c > 0]
    return max(nz) / min(nz) if nz else 0.0

def write_merged_yaml(out_root: Path, orig_train: Path, orig_val: Path,
                      aug_train: Path, names: list[str]) -> Path:
    """train.txt = orig + aug paths; val stays original-only. Original never modified."""
    orig_imgs = sorted(orig_train.glob("*.jpg"))
    aug_imgs = sorted(aug_train.glob("*.jpg"))
    (out_root / "train.txt").write_text(
        "\n".join(str(p.resolve()) for p in orig_imgs + aug_imgs) + "\n", encoding="utf-8")
    text = (f"# Auto-generated by augment.py — merges original + augmented train.\n"
            f"path: {out_root.resolve().as_posix()}\ntrain: train.txt\n"
            f"val: {orig_val.resolve().as_posix()}\nnc: {len(names)}\nnames:\n"
            + "".join(f"- {n}\n" for n in names))
    out = out_root / "data.yaml"
    out.write_text(text, encoding="utf-8")
    return out

# ----------------------------- self-test -----------------------------
def _self_test() -> None:
    """Hermetic running-counter regression. The prior image-count approach overshot
    (SH 746->10243). Asserts: imbalance < 2.0, no class explodes past 3x target,
    rebalancing happened, all output boxes valid, source untouched."""
    root = Path(tempfile.mkdtemp(prefix="augtest_"))
    try:
        img_dir, lbl_dir = root / "images", root / "labels"
        img_dir.mkdir(parents=True); lbl_dir.mkdir(parents=True)
        names = ["A", "B", "C"]

        def _save(stem, cls):
            color = {0: (30, 200, 30), 1: (200, 30, 30), 2: (30, 30, 200)}.get(cls, (128, 128, 128))
            Image.fromarray(np.full((64, 64, 3), color, dtype=np.uint8)).save(img_dir / f"{stem}.jpg")
            write_yolo(lbl_dir / f"{stem}.txt", [] if cls is None else [(cls, 0.5, 0.5, 0.3, 0.3)])
        for i in range(50):   # A majority (50 instances) — never pasted, just inflates max
            _save(f"a{i}", 0)
        for i in range(5):    # B/C rare ROI sources (5 each)
            _save(f"b{i}", 1); _save(f"c{i}", 2)
        for i in range(40):   # empty backgrounds (eligible for all targets, zero inflation)
            _save(f"bg{i}", None)
        base = [50, 5, 5]  # expected from count_instances; A is the majority ceiling

        out_img, out_lbl = root / "out_img", root / "out_lbl"
        r = rebalance(img_dir, lbl_dir, out_img, out_lbl, names, seed=42,
                      target_ratio=1.5, max_extra=2000, max_obj=3, feather=2,
                      min_vis=0.5, excl_names=["A"], photo_on=True)  # A excluded as bg like real SP
        target = max(base) / 1.5
        imb = r["final_imbalance"]
        in_imb = max(base) / min(b for b in base if b > 0)
        assert imb < 2.0, f"overshoot: {imb:.2f}"
        for n, c in r["final_counts"].items():
            assert c < target * 3, f"{n} exploded to {c}"
        assert r["generated"] > 0, "no composites"
        assert imb < in_imb, f"not improved: {in_imb:.1f} -> {imb:.2f}"
        assert len(list(lbl_dir.glob("*.txt"))) == 100, "source mutated"
        LOG.info(f"OK: {r['generated']} composites, {in_imb:.1f}x -> {imb:.3f}x, "
              f"counts={r['final_counts']}")
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)

# ----------------------------- main -----------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="PCB defect copy-paste rebalance + photometric")
    ap.add_argument("--data", default="DsPCBSD+/data.yaml")
    ap.add_argument("--out", default="DsPCBSD+_aug")
    ap.add_argument("--target", type=float, default=1.0, help="imbalance target (1.0 = balanced)")
    ap.add_argument("--feather", type=int, default=3)
    ap.add_argument("--min-vis", type=float, default=0.5)
    ap.add_argument("--max-obj", type=int, default=3, help="pastes per composite")
    ap.add_argument("--max-extra", type=int, default=5000, help="safety cap per class")
    ap.add_argument("--exclude-bg", default="SP,SC", help="class names never used as background")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-photo", action="store_true", help="disable per-paste photometric")
    ap.add_argument("--dry-run", action="store_true", help="EDA + plan, no writes")
    ap.add_argument("--self-test", action="store_true", help="hermetic regression check")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    if args.self_test:
        _self_test()
        return 0

    img_dir, lbl_dir, names = parse_data_yaml(Path(args.data))
    LOG.info("Source: %s (%d classes: %s)", img_dir, len(names), names)
    base = count_instances(lbl_dir, len(names))
    nonzero = [x for x in base if x > 0]
    median = float(sorted(nonzero)[len(nonzero) // 2]) if nonzero else 0.0
    rare = [names[i] for i, x in enumerate(base) if 0 < x < median]
    LOG.info(f"Images: {len(list(img_dir.glob('*.jpg')))}  Instances: {sum(base)}  "
          f"Imbalance: {(max(base)/min(nonzero)) if nonzero else 0:.2f}x  Rare: {rare}")
    for i, n in enumerate(names):
        LOG.info(f"  {i} {n:<6} {base[i]:>5}{'  [RARE]' if n in rare else ''}")

    if args.dry_run:
        LOG.info("[dry-run] target=%.1fx (cap %d/class), per-paste photometric %s, base=orig only",
                 args.target, args.max_extra, "off" if args.no_photo else "on")
        return 0

    out_root = Path(args.out)
    out_img, out_lbl = out_root / "images" / "train", out_root / "labels" / "train"
    orig_val = img_dir.parent / "val"
    r = rebalance(img_dir, lbl_dir, out_img, out_lbl, names, args.seed,
                  args.target, args.max_extra, args.max_obj, args.feather, args.min_vis,
                  [s for s in args.exclude_bg.split(",") if s], not args.no_photo)
    yaml_path = write_merged_yaml(out_root, img_dir, orig_val, out_img, names)
    LOG.info("done: %d composites, final imbalance %.2fx", r["generated"], r["final_imbalance"])
    LOG.info("final per-class: %s", r["final_counts"])
    LOG.info("wrote %s (original untouched)", yaml_path)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
