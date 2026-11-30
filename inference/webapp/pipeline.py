"""WebAPP pipeline wrapper around the RF-DETR inference module.

Single shared model instance + 1× warmup dummy batch at startup, so the
first real request from a browser doesn't pay the torch.compile / cuDNN
autotune cost. Exposes a thin facade that runs ``infer.run_inference_stream``
on a list of in-memory image paths under a per-job lock.

Why a per-job lock instead of true concurrency: rfdetr's compiled model is
fixed to one batch size, and the short-final-batch fallback re-strips the
optimized model. Two concurrent scans would race on that mutation. A single
worker is fine for a single-user demo (the actual throughput is ~214 img/s
on RTX 5090 — way faster than any human-paced demo could need).
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator

import torch  # used for cuda.is_available()

# webapp/ is a sibling of infer/. Add the infer/ dir to sys.path so
# `import infer` resolves regardless of how this module was reached.
import sys
_HERE = Path(__file__).resolve().parent
_INFER_DIR = _HERE.parent / "infer"
if str(_INFER_DIR) not in sys.path:
    sys.path.insert(0, str(_INFER_DIR))

import infer as _infer  # ponytail: infer/ has __init__.py now

LOG = logging.getLogger("webapp.pipeline")

# Stable, well-supported batch size for the WebAPP. The CLI exposes 8 by
# default; for a demo with 1-50 user-uploaded images per session, 8 is
# a good balance (larger batches don't help when total << batch_size).
WEBAPP_BATCH_SIZE = 8

# Confidence default. 0.3 matches the README's "recommended conf threshold".
# Browsers can't tune below 0.001 like the eval script does — 0.3 keeps
# the demo's results list clean (only confident detections shown).
DEFAULT_CONF = 0.3


class InferencePipeline:
    """Owns one shared RF-DETR model. Thread-safe via a single-job lock."""

    def __init__(
        self,
        weights: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        dtype: str = "fp16",
        batch_size: int = WEBAPP_BATCH_SIZE,
    ) -> None:
        self.weights = str(Path(weights).resolve())
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.model = None
        self.classes: list[str] = list(_infer.PCB_CLASSES)
        # One job at a time. See module docstring for why.
        self._job_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._loaded = False

    def load(self) -> None:
        """Load the model and run a single warmup batch.

        Idempotent — safe to call from multiple threads; the first call wins.
        Warmup is important: torch.compile + cuDNN autotune both pay their
        cost on the first call, and a demo's first user should see <2s,
        not 30s of compilation.
        """
        with self._load_lock:
            if self._loaded:
                return
            LOG.info("Loading model from %s (device=%s, dtype=%s, batch=%d)",
                     self.weights, self.device, self.dtype, self.batch_size)
            t0 = time.time()
            self.model = _infer.load_model(
                self.weights, self.device, dtype=self.dtype, batch_size=self.batch_size,
            )
            LOG.info("Model loaded in %.1fs", time.time() - t0)
            self._warmup()
            self._loaded = True
            LOG.info("Pipeline ready")

    def _warmup(self) -> None:
        """One dummy batch at the configured batch size to trigger compile.

        Uses tempfile — the dummy file is gone by the time we return, so
        nothing persists on disk between runs.
        """
        try:
            import numpy as np
            from PIL import Image
            dummy = Image.fromarray(
                np.full((64, 64, 3), 32, dtype=np.uint8), mode="RGB"
            )
            # batch_size images so the compiled model sees the same shape
            # it will see in production (avoiding a "Batch size mismatch"
            # re-compile on the first real call).
            tmp_paths = []
            for i in range(self.batch_size):
                fd, path = tempfile.mkstemp(suffix=".jpg", prefix="pcb_warmup_")
                os.close(fd)
                dummy.save(path)
                tmp_paths.append(path)
            t0 = time.time()
            _ = self.model.predict(
                tmp_paths, threshold=0.001, device=self.device, include_source_image=False,
            )
            LOG.info("Warmup pass done in %.1fs (batch=%d)", time.time() - t0, self.batch_size)
            for p in tmp_paths:
                try:
                    Path(p).unlink()
                except OSError:
                    pass
        except Exception as e:
            # Warmup is best-effort; if it fails, the first real request
            # will just pay the cold-start cost.
            LOG.warning("Warmup failed (ok, will pay cost on first request): %s", e)

    def is_ready(self) -> bool:
        return self._loaded

    def run(
        self,
        image_paths: list[Path],
        conf: float = DEFAULT_CONF,
    ) -> Iterator[tuple]:
        """Yields (event_kind, payload) tuples — same shape as
        ``infer.run_inference_stream``. Acquires the job lock for the
        whole run so concurrent browser sessions serialize.
        """
        if not self._loaded:
            self.load()
        if not image_paths:
            yield ("done", {"total": 0, "failed": 0, "elapsed_s": 0.0, "rate_img_per_s": 0.0})
            return
        with self._job_lock:
            yield from _infer.run_inference_stream(
                self.model, image_paths, conf, self.device, self.batch_size,
            )

    def class_color(self, class_name: str) -> tuple[int, int, int]:
        """Return the Okabe-Ito RGB tuple for a class name. Falls back to
        the last palette entry (gray) for unknown names."""
        try:
            idx = self.classes.index(class_name)
        except ValueError:
            idx = len(_infer.CLASS_COLORS) - 1
        return _infer.CLASS_COLORS[idx % len(_infer.CLASS_COLORS)]
