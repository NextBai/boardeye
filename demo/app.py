"""PCB 表面缺陷偵測：互動推論 Demo ／ Interactive Inference Demo.

一個模型、五張可追溯的官方範例圖、可自行上傳 PCB 影像即時推論。
One checkpoint, five traceable official example images, and live inference on
images you upload yourself.

權重只從公開 model repo 取得並在載入前核對 SHA-256；本目錄不內附權重。
Weights are pulled from the public model repo and hash-checked before loading;
no checkpoint is committed into this directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent

MODEL_REPO_ID = "LawrenceBai/rfdetr-l-pcb-defect"
WEIGHTS_FILE = "checkpoint_best_ema.pth"
WEIGHTS_SHA256 = "481c2ec0add64510a4e84b0f02efaf4273b00efcb8aa531ecaaa9f61094385b5"
NUM_CLASSES = 9
CLASS_NAMES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
# Okabe-Ito 色覺障礙安全配色（與倉庫 inference/infer/infer.py 同一來源）。
# Okabe-Ito colour-blind-safe palette, identical to the repo's inference code.
CLASS_COLORS = [
    (0, 114, 178), (230, 159, 0), (0, 0, 0), (240, 228, 66), (0, 158, 115),
    (213, 94, 0), (204, 121, 167), (86, 180, 233), (128, 128, 128),
]
DEFAULT_THRESHOLD = 0.30
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95

# 防呆上限：免費實例只有 2 vCPU／16 GB RAM，解圖階段先擋掉過大的上傳。
# Guards: the free instance has 2 vCPU and 16 GB RAM, so cap uploads before decode.
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
MIN_SIDE = 32
DISPLAY_UPSCALE = 2

EXAMPLES_DIR = HERE / "examples"
PROVENANCE = json.loads((EXAMPLES_DIR / "provenance.json").read_text(encoding="utf-8"))

REPO_URL = "https://github.com/NextBai/pcb-defect-detection"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO_ID}"
RESULTS_URL = "https://huggingface.co/spaces/LawrenceBai/pcb-defect-results"
BROWSER_DEMO_URL = "https://huggingface.co/spaces/LawrenceBai/pcb-defect-demo"
DATASET_URL = "https://figshare.com/articles/dataset/DsPCBSD_/24970329"

_model = None
_model_note = ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_model():
    """Load once per container, then pay the lazy first-call cost up front.

    本機實測：import＋載入權重＋首次推論共約 25 秒，之後才是每張約 1.2 秒。
    Measured locally: about 25 s to the first result, then roughly 1.2 s/image.
    """
    global _model, _model_note
    if _model is not None:
        return _model
    torch.set_num_threads(2)
    weights = Path(hf_hub_download(repo_type="model", repo_id=MODEL_REPO_ID,
                                   filename=WEIGHTS_FILE))
    actual = _sha256(weights)
    if actual != WEIGHTS_SHA256:
        raise RuntimeError(
            f"checkpoint SHA-256 不符：期望 {WEIGHTS_SHA256[:12]}…，實得 {actual[:12]}…"
        )
    from rfdetr import RFDETRLarge

    t0 = time.perf_counter()
    model = RFDETRLarge(pretrain_weights=str(weights), num_classes=NUM_CLASSES)
    dummy = Image.fromarray(
        np.random.default_rng(0).integers(0, 255, (226, 226, 3), dtype=np.uint8), "RGB"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "warmup.png"
        dummy.save(p)
        model.predict(str(p), threshold=DEFAULT_THRESHOLD, device="cpu",
                      include_source_image=False)
    _model_note = f"暖機完成，用時 {time.perf_counter() - t0:.1f} 秒"
    _model = model
    return model


get_model()  # 容器啟動即載入，第一位訪客不必等冷啟動。


def _font(size: int = 13):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _normalize_upload(path: str) -> tuple[Path, str]:
    """Validate and re-encode an upload as RGB PNG. Returns (path, note)."""
    src = Path(path)
    size = src.stat().st_size
    if size > MAX_UPLOAD_BYTES:
        raise gr.Error(f"檔案超過 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 上限，請改傳較小的影像。"
                       f" / File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB cap.")
    with Image.open(src) as im:
        fmt = im.format or ""
        w, h = im.size
        if w * h > MAX_PIXELS:
            raise gr.Error(f"解析度過高（{w}×{h}，上限 {MAX_PIXELS // 1_000_000} 百萬像素），"
                           "請先縮圖再上傳。 / Image too large; downscale first.")
        if min(w, h) < MIN_SIDE:
            raise gr.Error(f"邊長小於 {MIN_SIDE} px 無法可靠推論。 / Side shorter than {MIN_SIDE} px.")
        rgb = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
        if rgb.mode != "RGB":
            base = Image.new("RGB", rgb.size, (255, 255, 255))
            base.paste(rgb, mask=rgb.split()[-1])
            rgb = base
        fd, tmp = tempfile.mkstemp(suffix=".png", prefix="pcb_in_")
        os.close(fd)
        out = Path(tmp)
        rgb.save(out, "PNG")
    return out, f"{fmt or 'UNKNOWN'} {w}×{h}"


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _gt_matches(file_name: str, preds: list[dict]) -> dict | None:
    """For built-in examples only: score predictions against shipped ground truth."""
    entry = next((e for e in PROVENANCE["examples"] if e["file_name"] == file_name), None)
    if entry is None:
        return None
    used, matched, missed = set(), 0, []
    for g in entry["gt"]:
        x, y, w, h = g["bbox_xywh"]
        box = [x, y, x + w, y + h]
        best, best_iou = None, 0.0
        for i, p in enumerate(preds):
            if i in used or p["class"] != g["cls"]:
                continue
            v = _iou(box, p["xyxy"])
            if v > best_iou:
                best, best_iou = i, v
        if best is not None and best_iou >= 0.5:
            used.add(best)
            matched += 1
        else:
            missed.append(g["cls"])
    return {"gt_boxes": len(entry["gt"]), "matched": matched, "missed": missed,
            "extra": [p["class"] for i, p in enumerate(preds) if i not in used],
            "agreement_note": entry.get("agreement_note", "")}


def infer(image, threshold: float, show_labels: bool):
    if image is None:
        return None, [], "請先點擊內建範例或上傳一張 PCB 影像 ／ Pick a built-in example or upload an image first."
    src, image_note = _normalize_upload(image)
    model = get_model()
    t0 = time.perf_counter()
    result = model.predict(str(src), threshold=float(threshold), device="cpu",
                           include_source_image=False)
    elapsed = time.perf_counter() - t0

    preds: list[dict] = []
    if not result.is_empty():
        for xyxy, cls_id, score in zip(result.xyxy, result.class_id, result.confidence):
            cid = int(cls_id)
            if not (0 <= cid < NUM_CLASSES):
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            preds.append({
                "class": CLASS_NAMES[cid], "class_id": cid, "score": round(float(score), 4),
                "xyxy": [x1, y1, x2, y2],
                "bbox_xywh": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                "area_px2": round((x2 - x1) * (y2 - y1), 1),
            })

    with Image.open(src) as im:
        base = im.convert("RGB")
    scale = DISPLAY_UPSCALE
    canvas = base.resize((base.width * scale, base.height * scale), Image.LANCZOS)
    d = ImageDraw.Draw(canvas)
    fnt = _font(13)
    for p in preds:
        x1, y1, x2, y2 = (v * scale for v in p["xyxy"])
        color = CLASS_COLORS[p["class_id"] % len(CLASS_COLORS)]
        d.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if show_labels:
            label = f"{p['class']} {p['score']:.2f}"
            tb = d.textbbox((0, 0), label, font=fnt)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0, y1 - th - 2)
            d.rectangle([x1, ty, x1 + tw, ty + th], fill=color)
            d.text((x1, ty), label, fill=(255, 255, 255), font=fnt)

    rows = [[p["class"], CLASS_GLOSS[p["class"]], p["score"],
             ", ".join(str(v) for v in p["bbox_xywh"]), p["area_px2"]] for p in preds]

    by_class: dict[str, int] = {}
    for p in preds:
        by_class[p["class"]] = by_class.get(p["class"], 0) + 1
    summary = (
        f"**偵測結果 ／ Result**：{len(preds)} 個框，涵蓋 {len(by_class)} 類"
        f"（{', '.join(f'{k}×{v}' for k, v in sorted(by_class.items(), key=lambda kv: -kv[1])) or '無'}）"
        f"｜門檻 threshold {threshold:.2f}｜推論 {elapsed:.2f} 秒"
        f"｜輸入 {image_note}｜顯示為 {scale}× 放大"
    )
    gt = _gt_matches(Path(image).name, preds)
    if gt:
        summary += (
            f"\n\n> 此為內建範例，官方標註 {gt['gt_boxes']} 框；同類且 IoU≥0.5 命中 "
            f"{gt['matched']} 框"
            + (f"，漏失 {', '.join(gt['missed'])}" if gt["missed"] else "，無漏失")
            + (f"，多餘 {', '.join(gt['extra'])}" if gt["extra"] else "")
            + f"。{gt['agreement_note']}"
        )
    src.unlink(missing_ok=True)
    return canvas, rows, summary


# 定義欄刻意「英文名詞只出現一次」：實測 390 px 窄視窗下，原本「short（…）／ short」
# 這種雙語重複會讓儲存格寬度翻倍而被截斷，資訊量卻沒有增加。
CLASS_GLOSS = {
    "SH": "short：銅箔殘留造成短路",
    "SP": "spur：導體邊緣尖刺",
    "SC": "spurious copper：多餘銅",
    "OP": "open：導體斷路",
    "MB": "mouse bite：邊緣缺刻",
    "HB": "hole breakout：孔位偏離焊盤",
    "CS": "conductor scratch：導體刮傷",
    "CFO": "conductor foreign object：導體異物",
    "BMFO": "base material foreign object：基材異物",
}

ATTRIBUTION_MD = f"""
## 資料來源與授權 ／ Data provenance & licence

本 Demo 的內建範例圖取自公開資料集 **DsPCBSD+** 的 **val（驗證）切分**，為 CC BY 4.0 授權之再散布，
僅供研究展示。上游發布者為 Lv (2024)，完整署名如下：

> DsPCBSD+ by Shengping Lv et al., licensed under **CC BY 4.0**
> (<{DATASET_URL}>, DOI `10.6084/m9.figshare.24970329.v1`).
> Paper: Lv et al., *A dataset for deep learning based detection of printed circuit board
> surface defect*, Scientific Data 11:811 (2024), DOI `10.1038/s41597-024-03656-8`.

程式碼為 MIT（見 <{REPO_URL}> 的 `LICENSE`），資料為 CC BY 4.0（上游），兩者不得混為一談。
Code is MIT (see the repository `LICENSE`); the imagery is CC BY 4.0 (upstream). These do not merge.

### 為什麼是 val 而不是 test ／ Why val, not test

**DsPCBSD+ 上游沒有 test split**，官方只提供 train／val（8:2）。因此「未參與訓練」的切分只有 val 一個，
本 Demo 的範例圖全部取自該切分，並以腳本逐張比對 `train.txt`、`train.txt.bak` 與五份
`train_fold*.txt`，確認**零命中**後才收錄。每張圖的來源路徑、SHA-256、官方標註框數與本次命中
狀態記錄在 `examples/provenance.json`，可離線重核。

Upstream DsPCBSD+ publishes **no test split** — only train/val (8:2). So the only pool that is
provably absent from training is the validation split, and every example here comes from it.
Each file was checked against all shipped training manifests (`train.txt`, `train.txt.bak`,
`train_fold0..4.txt`) with zero hits before inclusion; path, SHA-256, GT box count and measured
agreement live in `examples/provenance.json`.

請注意：本專案的 mAP 也在同一份 val 上計算，且訓練時以該 val 挑選 checkpoint，因此範例圖帶有
輕微的**選點偏倚**，不代表未知產線影像的期望表現。
Note: the project's mAP is computed on this same val split and checkpoints were selected on it,
so these examples carry mild selection bias and are not an estimate for unseen production boards.
"""

LIMITS_MD = f"""
## 執行環境規格與限制 ／ Runtime spec & limits

- 本頁是**本機 Python／Gradio 版**：以 `python app.py` 起在 `127.0.0.1:7860`。原計畫把它託管成
  Hugging Face **免費 CPU basic（2 vCPU／16 GB RAM）** 的容器 Space，但免費帳號建立 Python 容器
  會直接得到 `402 Payment Required`，因此線上互動改由瀏覽器端版承擔（見上方連結）。
- 模型以 `torch 2.11.0+cpu`、`rfdetr==1.8.3` 執行；釋出權重的推理解析度為 **704 × 704**
  （訓練在 640 × 640，載入時不覆寫 `resolution` 故走 RF-DETR-L 預設）。
- 本機同版本實測：暖機後單張 **約 1.2 秒**（2 執行緒中位數 1,202 ms，1–12 張分佈
  1,095–1,290 ms）；首次啟動到第一個結果約 **25 秒**；記憶體峰值約 **687 MiB**。
- 推論採**單併發排隊**：同時只處理一張，其餘在佇列等待，避免 2 vCPU 被擠爆而全部超時。
- 上傳上限：15 MB、4,000 萬像素、邊長 ≥ 32 px；超出會直接擋下並說明原因。
- 模型只輸出邊界框與信心度，**不做缺陷計數、不判好壞、不給重工建議**。

This is the **local Python／Gradio version**: run `python app.py` and open `127.0.0.1:7860`.
Hosting it as a free **CPU basic** Space (2 vCPU / 16 GB RAM) was ruled out because creating a
Python-container Space on a free account returns `402 Payment Required`, so the hosted interactive
demo is the browser-side build linked above. It runs `torch 2.11.0+cpu` and `rfdetr==1.8.3`; the
released checkpoint infers at **704 × 704** (training used 640 × 640 and nothing overrides
`resolution` at load time). Locally measured with the same versions: ~1.2 s per image once warm,
~25 s from cold start to the first result, ~687 MiB peak RSS. Inference is
single-flight (one job at a time, the rest queue) so two vCPUs are never oversubscribed.
Upload caps: 15 MB, 40 MP, min side 32 px. The model emits boxes and scores only — no counting,
no accept/reject verdict, no rework advice.

**僅研究用途**：本頁面為學術展示，非產線 AOI 設備，不得作為出貨允收或重工判定依據。
**Research use only**: an academic showcase, not a production AOI station. Do not use it for
shipment acceptance or rework decisions.
"""


def _provenance_table_md() -> str:
    head = ("| 檔案 | 官方標註框 | GT 類別 | 來源切分 | SHA-256（前 12 碼） | 本機命中紀錄 |\n"
            "|---|---|---|---|---|---|\n")
    rows = []
    for e in PROVENANCE["examples"]:
        rows.append(
            f"| `{e['file_name']}` | {e['gt_boxes']} | {', '.join(e['gt_classes'])} | "
            f"{e['split']} | `{e['sha256'][:12]}` | {e['agreement_note']} |"
        )
    return head + "\n".join(rows)


DESCRIPTION_MD = f"""
# PCB 表面缺陷偵測：互動推論 Demo ／ Interactive Inference Demo

**RF-DETR-L（9 類）／ 研究展示，非產線工具 ／ research showcase, not a production AOI tool**

點下方任一張內建範例圖即立即推論，或上傳你自己的 PCB 影像；拖動門檻滑桿可觀察框數隨信心度變化。
Click any built-in example to run inference immediately, or upload your own PCB image; the
threshold slider shows how box count moves with confidence.

- 瀏覽器端線上版（推論跑在訪客自己的瀏覽器、影像不上傳）：<[{BROWSER_DEMO_URL}]({BROWSER_DEMO_URL})
- 程式碼與重現文件：<[{REPO_URL}]({REPO_URL})（本目錄原始碼在倉庫裡，可直接檢視）
- 權重：<[{MODEL_REPO_ID}]({MODEL_URL})，載入前核對 SHA-256 `481c2ec0…94385b5`
- 結果與決策板：<[{RESULTS_URL}]({RESULTS_URL})
"""

with gr.Blocks(title="PCB 缺陷偵測互動推論 Demo") as demo:
    gr.Markdown(DESCRIPTION_MD)

    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(type="filepath", label="輸入影像 ／ Input image",
                              sources=["upload", "clipboard"], height=260)
            thr = gr.Slider(MIN_THRESHOLD, MAX_THRESHOLD, value=DEFAULT_THRESHOLD, step=0.05,
                            label="信心度門檻 ／ Confidence threshold（拖曳放開即自動重跑；"
                                  "直接輸入數值請按「推論」）")
            labels = gr.Checkbox(True, label="顯示類別與信心度標籤 ／ Show class & score labels")
            run_btn = gr.Button("推論 ／ Run inference", variant="primary")
        with gr.Column(scale=1):
            img_out = gr.Image(type="pil", label="偵測視覺化 ／ Annotated result", height=300)
            table = gr.Dataframe(
                headers=["類別", "定義", "信心度", "bbox (x,y,w,h)", "面積 px²"],
                datatype=["str", "str", "number", "str", "number"],
                label="偵測清單 ／ Detections", row_count=(0, "dynamic"), column_count=(5, "fixed"),
                column_widths=[70, 210, 80, 150, 90], max_height=320, wrap=True,
            )
            summary = gr.Markdown()

    ex_inputs = [[str(EXAMPLES_DIR / e["file_name"]), DEFAULT_THRESHOLD, True]
                 for e in PROVENANCE["examples"]]
    gr.Examples(
        examples=ex_inputs,
        inputs=[img_in, thr, labels],
        fn=infer,
        outputs=[img_out, table, summary],
        cache_examples=False,
        example_labels=[f"{e['file_name']}｜{', '.join(e['gt_classes'])}"
                        for e in PROVENANCE["examples"]],
        label="內建範例（DsPCBSD+ val split，點一下即推論）／ Built-in examples (click to run)",
        run_on_click=True,
    )

    run_btn.click(fn=infer, inputs=[img_in, thr, labels], outputs=[img_out, table, summary],
                  api_name="infer")
    img_in.upload(fn=infer, inputs=[img_in, thr, labels], outputs=[img_out, table, summary])
    thr.release(fn=infer, inputs=[img_in, thr, labels], outputs=[img_out, table, summary])
    # 只接 release 不接 change：change 會隨拖曳連續觸發，免費 2 vCPU 會被自己的佇列淹沒。
    # 勾選框是離散事件，因此直接重跑，避免使用者以為按了沒反應。
    labels.change(fn=infer, inputs=[img_in, thr, labels], outputs=[img_out, table, summary])

    with gr.Accordion("每張範例的來源對帳 ／ Per-example provenance ledger", open=False):
        gr.Markdown(_provenance_table_md())
        gr.Markdown(f"上游切分事實：{PROVENANCE['upstream_note']}")
    with gr.Accordion("資料來源與授權（CC BY 4.0）／ Data provenance & licence", open=False):
        gr.Markdown(ATTRIBUTION_MD)
    with gr.Accordion("實例規格與限制 ／ Instance spec & limits", open=False):
        gr.Markdown(LIMITS_MD)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=50).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
        css_paths=[HERE / "style.css"],
    )
