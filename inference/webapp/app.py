"""Flask + Flask-SocketIO (eventlet) entry for the PCB Workbench WebAPP.

Architecture:
  * One eventlet WSGI server, single worker, single shared model instance
    (held in the InferencePipeline). The model is loaded on first request
    (or eagerly via ``WEBAPP_EAGER_LOAD=1``) and reused for the life of
    the process.
  * HTTP routes are minimal: ``/`` renders the page; everything else is
    driven by SocketIO events.
  * SocketIO events:
        - client -> server: 'scan' (list of file ids uploaded this session)
        - server -> client: 'log' (a status line for the side panel)
                           'progress' (done/total + rate)
                           'detection' (per-image result + data URL)
                           'done' (final summary)
                           'error' (catastrophic failure -- model not loaded etc.)

**No disk persistence.** Uploads land in a process-scope ``tempfile.TemporaryDirectory``
(cleaned up at process exit). Annotated PNGs are streamed back to the browser
as base64 data URLs inlined in the ``detection`` event -- no ``/annotated``
route, no on-disk copy. The whole pipeline is memory + temp.

Why eventlet: the demo is realtime -- a model takes 1-30s per image and
we want to stream progress. Eventlet's monkey-patching gives us non-blocking
sleeps inside the inference generator so SocketIO can still push updates.

Transport is resolved at import time (`_pick_async_mode`): eventlet when it is
installed, otherwise Flask-SocketIO's threading mode, where progress arrives over
HTTP long-polling instead of a WebSocket. Nothing in the event contract changes.
"""
from __future__ import annotations

import base64
import importlib.util
import logging
import os
import sys
import tempfile
import time
import uuid
import warnings
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit

from config_webapp import (
    CONF_THRESHOLD,
    CORS_ALLOWED_ORIGINS,
    MAX_CONTENT_LENGTH,
    RATE_LIMIT_RPM,
    WARMUP_BATCH_SIZE,
)

# --- Silence upstream noise that the user can't act on ---
def _silence_upstream_noise() -> None:
    import types

    class _RFDETRLogger(logging.Logger):
        def __init__(self, name, level=logging.NOTSET):
            super().__init__(name, level)
            self._warned_once = set()

        def warning_once(self, msg, *args, **kwargs):
            if msg not in self._warned_once:
                self._warned_once.add(msg)
                self.warning(msg, *args, **kwargs)

    def get_logger(name: str = "rf-detr", level=None):  # noqa: ARG001
        logger = logging.getLogger(name)
        if not isinstance(logger, _RFDETRLogger):
            logger.__class__ = _RFDETRLogger
            if not hasattr(logger, "_warned_once"):
                logger._warned_once = set()
        logger.setLevel(logging.ERROR)
        return logger

    mod = types.ModuleType("rfdetr.utilities.logger")
    mod.get_logger = get_logger
    mod._RFDETRLogger = _RFDETRLogger
    sys.modules.setdefault("rfdetr.utilities.logger", mod)

    try:
        import transformers.utils.logging as _tx_logging  # noqa: F401
        _tx_logging._default_handler = True
        logging.getLogger("transformers").setLevel(logging.ERROR)
    except ImportError:
        pass

    warnings.filterwarnings("ignore", category=FutureWarning, module=r"rfdetr.*")
    warnings.filterwarnings("ignore", message=r".*loss_type.*", category=UserWarning)
    try:
        from torch.jit import TracerWarning
        warnings.filterwarnings("ignore", category=TracerWarning)
    except ImportError:
        pass

    for noisy in ("torchvision", "huggingface_hub", "transformers", "transformers.trainer"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


# --- Import pipeline (sibling module) ---
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from pipeline import InferencePipeline, WEBAPP_BATCH_SIZE  # noqa: E402

LOG = logging.getLogger("webapp.app")

# --- Temp storage ---
_TEMP_DIR = tempfile.TemporaryDirectory(prefix="pcb_workbench_")
UPLOAD_ROOT = Path(_TEMP_DIR.name)
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

# --- Rate limiter (in-memory token bucket, per-IP) ---
class _TokenBucket:
    """Simple per-IP token bucket. Refills RATE_LIMIT_RPM tokens per 60s."""

    def __init__(self, rpm: int = RATE_LIMIT_RPM):
        self._rpm = rpm
        self._buckets: dict[str, list[float]] = defaultdict(list)

    def allow(self, ip: str) -> bool:
        now = time.time()
        bucket = self._buckets[ip]
        # Evict tokens older than 60s
        cutoff = now - 60.0
        bucket[:] = [t for t in bucket if t > cutoff]
        if len(bucket) >= self._rpm:
            return False
        bucket.append(now)
        return True


_rate_limiter = _TokenBucket()

# --- Flask app ---
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH  # 16 MB

# --- SocketIO ---
_silence_upstream_noise()
_cors = CORS_ALLOWED_ORIGINS if CORS_ALLOWED_ORIGINS else None


def _pick_async_mode() -> str:
    """Choose the SocketIO transport from what is actually installed.

    The demo is designed around eventlet (see module docstring) and the pinned
    stack in ``inference/infer/requirements.txt`` installs it. Hard-coding
    ``async_mode="eventlet"`` anyway was a real defect: ``requirements_webapp.txt``
    and a bare CI runner do not pull eventlet, and python-engineio then raises
    ``ValueError: Invalid async_mode specified`` *at import time*, which makes the
    whole module untestable outside the author's machine. Selecting the best
    available server keeps the intended transport when eventlet is present and
    degrades to HTTP long-polling when it is not.
    """
    for mode in ("eventlet", "gevent", "threading"):
        if importlib.util.find_spec(mode) is not None:
            return mode
    return "threading"


_ASYNC_MODE = _pick_async_mode()
if _ASYNC_MODE != "eventlet":
    LOG.info(
        "SocketIO async_mode=%s -- eventlet is not installed, so progress events fall back to "
        "HTTP long-polling. Install eventlet (pinned stack) for the intended streaming transport.",
        _ASYNC_MODE,
    )
socketio = SocketIO(app, async_mode=_ASYNC_MODE, cors_allowed_origins=_cors, logger=False, engineio_logger=False)

# --- Pipeline (lazy / eager) ---
WEIGHTS = os.environ.get(
    "WEBAPP_WEIGHTS",
    str((_HERE.parent / "infer" / "checkpoint_best_ema.pth").resolve()),
)
pipeline = InferencePipeline(
    weights=WEIGHTS,
    device=os.environ.get("WEBAPP_DEVICE", "cuda" if __import__("torch").cuda.is_available() else "cpu"),
    dtype=os.environ.get("WEBAPP_DTYPE", "fp16"),
    batch_size=int(os.environ.get("WEBAPP_BATCH_SIZE", str(WEBAPP_BATCH_SIZE))),
)

# Per-session state
sessions: dict[str, dict] = {}

# --- Drawing (bbox overlay for the browser) ---
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

# Load infer module for CLASS_COLORS
sys.path.insert(0, str(_HERE.parent / "infer"))
import infer as _infer  # noqa: E402, F401 (needed for CLASS_COLORS)

def _load_font(size: int = 14) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _draw_boxes_png(image_path: Path, detections: list, font) -> bytes:
    """Draw bboxes on the image and return PNG bytes (no disk write)."""
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
    draw = ImageDraw.Draw(img)
    for det in detections:
        x, y, w, h = det["bbox"]
        x2, y2 = x + w, y + h
        cls_id = det["category_id"] - 1
        color = _infer.CLASS_COLORS[cls_id % len(_infer.CLASS_COLORS)]
        draw.rectangle([x, y, x2, y2], outline=color, width=2)
        label = f"{det['category_name']} {det['score']:.2f}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y - th - 2)
        draw.rectangle([x, ty, x + tw, ty + th], fill=color)
        draw.text((x, ty), label, fill=(255, 255, 255), font=font)
    buf = BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


# --- HTTP routes ---

@app.route("/")
def index():
    return render_template(
        "index.html",
        classes=pipeline.classes,
        num_classes=len(pipeline.classes),
        default_conf=CONF_THRESHOLD,
    )


@app.route("/health")
def health():
    ready = pipeline.is_ready()
    status_code = 200 if ready else 503
    return jsonify({
        "status": "ok" if ready else "model_not_loaded",
        "model_loaded": ready,
        "device": pipeline.device,
        "dtype": pipeline.dtype,
        "batch_size": pipeline.batch_size,
    }), status_code


@app.route("/upload", methods=["POST"])
def upload():
    """Receive one or more image files. Returns per-file {id, name, size}."""
    # Rate limit check
    client_ip = request.remote_addr or "unknown"
    if not _rate_limiter.allow(client_ip):
        return jsonify({"error": "rate limit exceeded (max 5 req/min)"}), 429

    if "files" not in request.files:
        return jsonify({"error": "no files"}), 400
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "empty file list"}), 400

    sid = request.headers.get("X-Session") or uuid.uuid4().hex
    session = sessions.setdefault(sid, {"files": {}})
    LOG.info("upload: sid=%s file_count=%d session_total=%d", sid, len(files), len(sessions))
    out = []
    for idx, f in enumerate(files):
        if not f or not f.filename:
            continue
        ext = Path(f.filename).suffix.lower() or ".jpg"
        if ext not in _infer.SUPPORTED_EXTS:
            out.append({"name": f.filename, "error": f"unsupported extension {ext}"})
            continue
        file_id = f"{idx:03d}_{uuid.uuid4().hex[:6]}{ext}"
        abs_path = UPLOAD_ROOT / file_id
        f.save(abs_path)
        session["files"][file_id] = {
            "abs_path": str(abs_path),
            "name": f.filename,
        }
        out.append({
            "id": file_id,
            "name": f.filename,
            "size": abs_path.stat().st_size,
        })

    return jsonify({"session": sid, "files": out})


# --- SocketIO events ---

@socketio.on("connect")
def on_connect():
    sid = request.sid
    sessions.setdefault(sid, {"files": {}})
    LOG.info("client connected sid=%s", sid)
    emit("log", {"level": "info", "msg": f"connected . sid={sid[:8]}"})


@socketio.on("disconnect")
def on_disconnect():
    LOG.info("client disconnected sid=%s", request.sid)


@socketio.on("scan")
def on_scan(data):
    """Run inference over a set of file ids for this session."""
    sid = request.sid
    payload = data or {}
    target_session = payload.get("session") or sid
    ids = payload.get("ids") or []
    conf = float(payload.get("conf", CONF_THRESHOLD))
    LOG.info("scan received from sid=%s session=%s ids=%s conf=%.2f", sid, target_session, ids, conf)

    session = sessions.get(target_session)
    if not session:
        LOG.warning("scan: unknown session %s (have: %s)", target_session, list(sessions.keys())[:3])
        emit("error", {"msg": f"unknown session {target_session}"})
        return

    files = session["files"]
    paths = []
    file_meta = []
    for fid in ids:
        meta = files.get(fid)
        if not meta:
            emit("log", {"level": "warn", "msg": f"unknown file id {fid}, skipped"})
            continue
        p = Path(meta["abs_path"])
        if not p.exists():
            emit("log", {"level": "warn", "msg": f"missing file {p.name}, skipped"})
            continue
        paths.append(p)
        file_meta.append({"id": fid, "name": meta["name"]})

    if not paths:
        emit("error", {"msg": "no valid files to scan"})
        return

    emit("log", {
        "level": "info",
        "msg": f"scan start . {len(paths)} file(s) . conf={conf:.2f} . device={pipeline.device} . dtype={pipeline.dtype}",
    })

    path_to_fid: dict[Path, str] = {
        p: meta["id"] for p, meta in zip(paths, file_meta)
    }

    # Eager-load the model on the first scan (warmup included).
    if not pipeline.is_ready():
        emit("log", {"level": "info", "msg": "loading model (first scan, ~30s warmup)..."})
        socketio.sleep(0)  # flush
        pipeline.load()
        emit("log", {"level": "info", "msg": "model ready"})

    emit("log", {"level": "info", "msg": f"running inference @ batch={pipeline.batch_size}"})
    socketio.sleep(0)

    font = _load_font(14)
    LOG.info("scan: starting inference with %d paths", len(paths))

    try:
        n_events = 0
        for kind, payload_ev in pipeline.run(paths, conf=conf):
            n_events += 1
            LOG.info("scan: event %d kind=%s", n_events, kind)
            if kind == "progress":
                emit("progress", payload_ev, broadcast=True)
                socketio.sleep(0)
            elif kind == "result":
                src_name = Path(payload_ev["image_path"]).name
                fid = path_to_fid.get(Path(payload_ev["image_path"]))
                annotated_data_url = None
                if payload_ev["detections"]:
                    try:
                        png_bytes = _draw_boxes_png(
                            Path(payload_ev["image_path"]),
                            payload_ev["detections"],
                            font=font,
                        )
                        b64 = base64.b64encode(png_bytes).decode("ascii")
                        annotated_data_url = f"data:image/png;base64,{b64}"
                    except Exception as e:
                        LOG.warning("annotate failed for %s: %s", src_name, e)
                emit("detection", {
                    "id": fid,
                    "name": payload_ev["image"],
                    "detections": payload_ev["detections"],
                    "annotated_data_url": annotated_data_url,
                }, broadcast=True)
                LOG.info("scan: emitted detection for %s (%d dets) to all clients", src_name, len(payload_ev["detections"]))
                socketio.sleep(0)
            elif kind == "failed":
                name, err = payload_ev
                emit("log", {"level": "warn", "msg": f"failed . {name} . {err}"})
            elif kind == "done":
                emit("log", {
                    "level": "info",
                    "msg": (f"done . {payload_ev['total']} file(s) . "
                            f"{payload_ev['failed']} failed . "
                            f"{payload_ev['elapsed_s']:.2f}s . "
                            f"{payload_ev['rate_img_per_s']:.1f} img/s"),
                })
                emit("done", payload_ev)
                socketio.sleep(0)
    except Exception as e:
        LOG.exception("scan crashed for sid=%s", sid)
        emit("error", {"msg": f"{type(e).__name__}: {e}"})


# --- Boot ---

def _maybe_eager_load() -> None:
    try:
        pipeline.load()
    except Exception as e:
        LOG.warning("eager load failed: %s -- will retry on first scan", e)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    LOG.info("PCB Workbench WebAPP starting on http://127.0.0.1:5000")
    _maybe_eager_load()
    socketio.run(app, host="127.0.0.1", port=5000, debug=False, use_reloader=False)
