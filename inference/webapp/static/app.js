/* PCB AOI — client controller.
   The plate is editorial: the image is the protagonist, bboxes are the
   only UI. State is plain; the only complex thing is bbox/card/margin
   sync — click a bbox, the matching margin note highlights; click a
   margin note, the matching bbox activates. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const els = {
    plate:            $(".plate"),
    command:          $("[data-add-btn]"),
    stage:            $("[data-stage]"),
    stageEmpty:       $("[data-stage-empty]"),
    stageLoaded:      $("[data-stage-loaded]"),
    stageHeadline:    $(".stage__headline"),
    viewport:         $("[data-viewport]"),
    stagePlate:       $("[data-stage-plate]"),
    stageImage:       $("[data-stage-image]"),
    bboxLayer:        $("[data-bbox-layer]"),
    scanLine:         $("[data-scan-line]"),
    metaPx:           $("[data-meta-px]"),
    metaMm:           $("[data-meta-mm]"),
    seal:             $("[data-seal]"),
    zoomIn:           $("[data-zoom-in]"),
    zoomOut:          $("[data-zoom-out]"),
    zoomReset:        $("[data-zoom-reset]"),
    zoomReadout:      $("[data-zoom-readout]"),
    marginList:       $("[data-margin-list]"),
    marginCount:      $("[data-margin-count]"),
    queue:            $("[data-queue]"),
    colophon:         $("[data-colophon]"),
    colophonLine:     $("[data-colophon-line]"),
    fileInput:        null, // attached lazily
  };

  // ----- State -----
  // files:    id -> {id, name, blobUrl, detections, annotatedDataUrl, current, w, h}
  // bboxes:   flat list of all rendered bboxes (across current file), each
  //           has {id, fileId, detIndex, dom (button ref), cardDom}
  // hidden:   Set<bboxId> — bboxes the user has clicked to hide
  const state = {
    files: new Map(),
    currentFileId: null,
    session: null,
    scanning: false,
    queue: [],

    zoom: 1,
    panX: 0,
    panY: 0,

    bboxes: [],
    hidden: new Set(),
    activeBboxId: null,
  };

  const ZOOM_MIN = 0.5;
  const ZOOM_MAX = 8;

  // ----- Class metadata (9 Okabe-Ito colors as CSS vars) -----
  const CLASS_META = {
    1: { code: "SH",  name: "Solder hole",         color: "var(--cls-1)" },
    2: { code: "SP",  name: "Spurious copper",     color: "var(--cls-2)" },
    3: { code: "SC",  name: "Short circuit",       color: "var(--cls-3)" },
    4: { code: "OP",  name: "Open circuit",        color: "var(--cls-4)" },
    5: { code: "MB",  name: "Mouse bite",          color: "var(--cls-5)" },
    6: { code: "HB",  name: "Hole breakout",       color: "var(--cls-6)" },
    7: { code: "CS",  name: "Copper splash",       color: "var(--cls-7)" },
    8: { code: "CFO", name: "Conducting filament", color: "var(--cls-8)" },
    9: { code: "BMFO",name: "Burnt mark",          color: "var(--cls-9)" },
  };

  // ----- Tiny utils -----
  const escapeHtml = (s) => String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  function setColophon(text) {
    els.colophonLine.textContent = text || "—";
  }

  // ----- Zoom / pan -----
  // The meta strip in the top-right of the viewport shows two real
  // values: the image's pixel dimensions (fixed) and the current
  // mm-per-grid ratio (changes with zoom). 1 grid = 1 mm at 1.0× —
  // a real AOI microscope convention.
  function updateViewportMeta() {
    if (!els.metaPx || !els.metaMm) return;
    const w = state.currentFileId ? state.files.get(state.currentFileId)?.w : 0;
    const h = state.currentFileId ? state.files.get(state.currentFileId)?.h : 0;
    if (w && h) {
      els.metaPx.textContent = `${w} × ${h} px`;
    } else {
      els.metaPx.textContent = `— × — px`;
    }
    // 1 image px = 1 mm at 1.0×; scales inversely with zoom.
    const mmPerGrid = (1 / state.zoom).toFixed(2);
    els.metaMm.textContent = `${mmPerGrid} mm`;
  }
  function applyZoom() {
    // The image and the bboxes share a wrapper (.viewport__plate).
    // A single transform on the wrapper scales them together, so the
    // bboxes stay registered to the image under any zoom level.
    const t = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    if (els.stagePlate) {
      els.stagePlate.style.transform = t;
    } else {
      // Defensive: pre-fix markup fallback.
      els.stageImage.style.transform = t;
      state.bboxes.forEach((b) => { if (b.dom) b.dom.style.transform = t; });
    }
    if (els.zoomReadout) {
      els.zoomReadout.textContent = `${state.zoom.toFixed(1)}×`;
    }
    updateViewportMeta();
  }
  function resetZoom() {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
    applyZoom();
  }
  function setZoom(next, anchor) {
    const z = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, next));
    if (z === state.zoom) return;
    if (anchor && els.viewport) {
      const rect = els.viewport.getBoundingClientRect();
      const cx = rect.width / 2;
      const cy = rect.height / 2;
      const ax = anchor.x - cx - state.panX;
      const ay = anchor.y - cy - state.panY;
      const k = z / state.zoom;
      state.panX -= ax * (k - 1);
      state.panY -= ay * (k - 1);
    }
    state.zoom = z;
    applyZoom();
  }

  // ----- Bbox id helpers -----
  // Each bbox gets a stable string id: "<fileId>:<detIndex>". This is
  // used for both the DOM data attribute and the visibility Set, so
  // a "hide" persists across re-renders of the same file.
  const bboxId = (fileId, detIndex) => `${fileId}::${detIndex}`;

  // ----- Drawing bboxes + margin notes (the only UI) -----
  function clearBboxes() {
    els.bboxLayer.innerHTML = "";
    els.marginList.innerHTML = "";
    state.bboxes = [];
    state.activeBboxId = null;
    updateMarginCount();
  }

  function drawBboxes(file) {
    clearBboxes();
    if (!file || !file.detections || !file.detections.length) {
      // Empty detection — leave margin in the "no findings" state.
      const li = document.createElement("li");
      li.className = "margin__empty";
      li.innerHTML = `
        <span class="margin__empty-line-1">No defects detected.</span>
        <span class="margin__empty-line-2">Inspection passed.</span>
      `;
      els.marginList.appendChild(li);
      return;
    }
    const imgW = file.w || file.detections[0].bbox[2] || 1;
    const imgH = file.h || file.detections[0].bbox[3] || 1;

    file.detections.forEach((d, detIndex) => {
      const [x, y, w, h] = d.bbox; // xywh
      const meta = CLASS_META[d.category_id] || { code: "?", name: "—", color: "var(--ink)" };
      const id = bboxId(file.id, detIndex);
      const hidden = state.hidden.has(id);

      // ── Bbox in viewport (a real <button>) ──
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "bbox" + (hidden ? " is-hidden" : "");
      btn.dataset.bboxId = id;
      btn.dataset.categoryId = d.category_id;
      btn.setAttribute("aria-label", `${meta.name}, score ${d.score.toFixed(2)}`);
      btn.style.setProperty("--cls", meta.color);
      // Percent of image dimensions, so it tracks the image under zoom.
      btn.style.left   = `${(x / imgW) * 100}%`;
      btn.style.top    = `${(y / imgH) * 100}%`;
      btn.style.width  = `${(w / imgW) * 100}%`;
      btn.style.height = `${(h / imgH) * 100}%`;
      btn.style.animationDelay = `${Math.min(detIndex * 60, 360)}ms`;

      // Flip the expanded card to the left if the bbox is on the right
      // half of the image — keeps the card on screen.
      const flip = (x / imgW) > 0.55;
      if (flip) btn.classList.add("is-flip");

      // Code chip (top-left) — just the 4-letter class code, on a paper
      // background with a left swatch in the class color.
      const chip = document.createElement("span");
      chip.className = "bbox__chip";
      chip.textContent = meta.code;
      btn.appendChild(chip);

      // Score chip (top-right) — only shows on hover/active.
      const score = document.createElement("span");
      score.className = "bbox__score";
      score.textContent = d.score.toFixed(2);
      btn.appendChild(score);

      // Connector line (the hairline from bbox to card)
      const connector = document.createElement("span");
      connector.className = "bbox__connector";
      btn.appendChild(connector);

      // Expanded card (the bbox's data sheet — name + coords + score).
      const card = document.createElement("div");
      card.className = "bbox__card";
      const x2p = ((x + w) / imgW * 100).toFixed(1);
      const y2p = ((y + h) / imgH * 100).toFixed(1);
      card.innerHTML = `
        <p class="bbox__card-class">${meta.code}</p>
        <h3 class="bbox__card-name">${meta.name}</h3>
        <div class="bbox__card-rule"></div>
        <p class="bbox__card-coord"><span>x1</span>${(x / imgW * 100).toFixed(1)}%</p>
        <p class="bbox__card-coord"><span>y1</span>${(y / imgH * 100).toFixed(1)}%</p>
        <p class="bbox__card-coord"><span>x2</span>${x2p}%</p>
        <p class="bbox__card-coord"><span>y2</span>${y2p}%</p>
      `;
      btn.appendChild(card);

      // Click toggles the active card. Clicking again (or clicking
      // outside any bbox) closes it.
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.activeBboxId === id) {
          setActiveBbox(null);
        } else {
          setActiveBbox(id);
        }
      });
      // Prevent the card's own clicks from re-triggering the bbox.
      card.addEventListener("click", (e) => e.stopPropagation());

      els.bboxLayer.appendChild(btn);

      // ── Margin note (curator-style) ──
      const note = document.createElement("li");
      note.className = "margin__item" + (hidden ? " is-hidden" : "");
      note.dataset.bboxId = id;
      note.style.setProperty("--cls", meta.color);
      // Row 1: class name. Row 2: class code + size. Row 3: coordinates.
      // Score is intentionally omitted — it lives on the bbox chip
      // only when needed, and the active card surfaces it on demand.
      note.innerHTML = `
        <h4 class="margin__item-class">${meta.name}</h4>
        <p class="margin__item-code">${meta.code} · ${(w / imgW * 100).toFixed(0)}×${(h / imgH * 100).toFixed(0)}%</p>
        <p class="margin__item-coord">x&nbsp;${(x / imgW * 100).toFixed(0)}%→${x2p}% &nbsp; y&nbsp;${(y / imgH * 100).toFixed(0)}%→${y2p}%</p>
      `;
      note.addEventListener("click", () => {
        if (state.activeBboxId === id) {
          setActiveBbox(null);
        } else {
          setActiveBbox(id);
          // Center the active bbox in the viewport if it's off-screen.
          focusBboxInViewport(btn);
        }
      });
      els.marginList.appendChild(note);

      state.bboxes.push({ id, fileId: file.id, detIndex, dom: btn, noteDom: note });
    });
    updateMarginCount();
  }

  function updateMarginCount() {
    const n = state.bboxes.filter((b) => !state.hidden.has(b.id)).length;
    els.marginCount.textContent = `${n} finding${n === 1 ? "" : "s"}`;
  }

  function setActiveBbox(id) {
    state.activeBboxId = id;
    state.bboxes.forEach((b) => {
      const isActive = b.id === id;
      if (b.dom) b.dom.classList.toggle("is-active", isActive);
      if (b.noteDom) b.noteDom.classList.toggle("is-active", isActive);
    });
  }

  // After a margin click, pan the image so the bbox is roughly
  // centered in the viewport.
  function focusBboxInViewport(btn) {
    if (!btn || !els.viewport) return;
    const rect = els.viewport.getBoundingClientRect();
    const bbox = btn.getBoundingClientRect();
    const dx = (rect.width / 2) - (bbox.left + bbox.width / 2);
    const dy = (rect.height / 2) - (bbox.top + bbox.height / 2);
    if (state.zoom > 1.2 && (Math.abs(dx) > 4 || Math.abs(dy) > 4)) {
      state.panX += dx;
      state.panY += dy;
      applyZoom();
    }
  }

  // ----- Queue (film strip at bottom) -----
  function renderQueue() {
    els.queue.innerHTML = "";
    state.files.forEach((f, id) => {
      const el = document.createElement("div");
      el.className = "queue__thumb" + (id === state.currentFileId ? " is-active" : "");
      el.title = f.name;
      const det = f.detections ? f.detections.length : 0;
      el.innerHTML = `
        <img alt="" src="${f.blobUrl}" />
        ${det ? `<span class="queue__thumb-count">${det}</span>` : ""}
      `;
      el.addEventListener("click", () => showFile(id));
      els.queue.appendChild(el);
    });
  }

  // ----- Showing / hiding the loaded state -----
  function showEmpty() {
    els.stageEmpty.hidden = false;
    els.stageLoaded.hidden = true;
    state.currentFileId = null;
    state.bboxes = [];
    state.activeBboxId = null;
    els.seal.classList.remove("is-armed");
    els.scanLine.classList.remove("is-scanning");
    setColophon("—");
  }

  function showFile(fileId) {
    const f = state.files.get(fileId);
    if (!f) return;
    state.currentFileId = fileId;
    state.hidden = new Set();  // reset hidden when switching specimens
    els.stageEmpty.hidden = true;
    els.stageLoaded.hidden = false;

    // Pre-load the image so we know its real dimensions.
    els.stageImage.onload = () => {
      f.w = els.stageImage.naturalWidth;
      f.h = els.stageImage.naturalHeight;
      drawBboxes(f);
      resetZoom();
      updateViewportMeta();
    };
    els.stageImage.src = f.blobUrl;
    renderQueue();
  }

  // ----- File handling + auto scan -----
  function addFiles(fileList) {
    if (!fileList || fileList.length === 0) return;
    // Snapshot the FileList before the change handler resets it.
    const incoming = Array.from(fileList);
    const fd = new FormData();
    incoming.forEach((f) => fd.append("files", f, f.name));
    fetch("/upload", {
      method: "POST",
      headers: state.session ? { "X-Session": state.session } : {},
      body: fd,
    })
      .then((r) => r.json())
      .then((resp) => {
        if (resp.error) { setColophon("upload failed: " + resp.error); return; }
        state.session = resp.session;
        resp.files.forEach((f) => {
          if (f.error) { setColophon(`${f.name}: ${f.error}`); return; }
          const blob = incoming.find((bl) => bl.name === f.name);
          const blobUrl = blob ? URL.createObjectURL(blob) : "";
          const prior = state.files.get(f.id);
          if (prior && prior.blobUrl) URL.revokeObjectURL(prior.blobUrl);
          state.files.set(f.id, {
            id: f.id, name: f.name, size: f.size, blobUrl,
            detections: null, annotatedDataUrl: null,
            w: 0, h: 0,
          });
          if (!state.queue.includes(f.id)) state.queue.push(f.id);
        });
        setColophon(`uploaded ${resp.files.length} specimen${resp.files.length === 1 ? "" : "s"} · running scan`);
        renderQueue();
        if (!state.currentFileId && state.queue.length > 0) {
          showFile(state.queue[0]);
        }
        startScan();
      })
      .catch((e) => setColophon("upload error: " + e));
  }

  // ----- SocketIO -----
  let socket = null;
  function connect() {
    socket = io({ transports: ["websocket", "polling"] });
    socket.on("progress", (data) => {
      const rate = data.rate_img_per_s || 0;
      setColophon(`scanning · ${data.done}/${data.total} · ${rate.toFixed(1)} img/s`);
    });
    socket.on("detection", (data) => {
      const f = state.files.get(data.id);
      if (!f) return;
      f.detections = data.detections;
      f.annotatedDataUrl = data.annotated_data_url;
      if (state.currentFileId === f.id) drawBboxes(f);
      renderQueue();
    });
    socket.on("done", (data) => {
      state.scanning = false;
      els.scanLine.classList.remove("is-scanning");
      // Stamp the seal — it presses in with the springy ease.
      els.seal.classList.remove("is-armed");
      // force reflow so the animation restarts even on re-stamp
      void els.seal.offsetWidth;
      els.seal.classList.add("is-armed");
      setColophon(
        `done · ${data.total} specimen${data.total === 1 ? "" : "s"} · ` +
        `${data.failed} failed · ${data.elapsed_s.toFixed(2)}s · ` +
        `${data.rate_img_per_s.toFixed(1)} img/s`
      );
    });
    socket.on("error", (data) => {
      state.scanning = false;
      els.scanLine.classList.remove("is-scanning");
      setColophon("error: " + (data.msg || "unknown"));
    });
  }

  function startScan() {
    if (state.queue.length === 0 || !socket || !socket.connected) return;
    state.scanning = true;
    els.scanLine.classList.add("is-scanning");
    setColophon("starting scan");
    socket.emit("scan", { session: state.session, ids: state.queue.slice(), conf: 0.3 });
  }

  // ----- Wire up events -----
  function wireEvents() {
    function ensureFileInput() {
      if (!els.fileInput) {
        els.fileInput = document.createElement("input");
        els.fileInput.type = "file";
        els.fileInput.accept = "image/*";
        els.fileInput.multiple = true;
        els.fileInput.hidden = true;
        els.fileInput.addEventListener("change", (e) => {
          addFiles(e.target.files);
          e.target.value = "";
        });
        document.body.appendChild(els.fileInput);
      }
      return els.fileInput;
    }
    const onPick = () => ensureFileInput().click();
    if (els.command) els.command.addEventListener("click", onPick);

    // Click anywhere on the empty stage (headline, plate area) = open picker.
    if (els.stageEmpty) els.stageEmpty.addEventListener("click", onPick);
    if (els.stage) {
      els.stage.addEventListener("click", (e) => {
        // If the user clicked a bbox or its card, don't fall through.
        if (e.target.closest(".bbox")) return;
        if (state.currentFileId) {
          // Active-state click closes the active card.
          setActiveBbox(null);
        } else {
          onPick();
        }
      });
    }

    // The whole plate accepts drops in either state.
    const dropTarget = els.plate || document.body;
    ["dragenter", "dragover"].forEach((ev) =>
      dropTarget.addEventListener(ev, (e) => {
        e.preventDefault();
        els.stage.classList.add("is-drag");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dropTarget.addEventListener(ev, (e) => {
        e.preventDefault();
        els.stage.classList.remove("is-drag");
      })
    );
    dropTarget.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files) addFiles(e.dataTransfer.files);
    });

    // Paste from clipboard — works from anywhere.
    window.addEventListener("paste", (e) => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      const files = [];
      for (const it of items) {
        if (it.kind === "file") {
          const f = it.getAsFile();
          if (f && f.type.startsWith("image/")) files.push(f);
        }
      }
      if (files.length > 0) {
        e.preventDefault();
        const dt = new DataTransfer();
        files.forEach((f) => dt.items.add(f));
        addFiles(dt.files);
      }
    });

    // ----- Zoom buttons + wheel + pan -----
    if (els.zoomIn)   els.zoomIn.addEventListener("click",   () => setZoom(state.zoom * 1.5));
    if (els.zoomOut)  els.zoomOut.addEventListener("click",  () => setZoom(state.zoom / 1.5));
    if (els.zoomReset) els.zoomReset.addEventListener("click", () => resetZoom());

    if (els.viewport) {
      els.viewport.addEventListener("wheel", (e) => {
        if (!state.currentFileId) return;
        e.preventDefault();
        const rect = els.viewport.getBoundingClientRect();
        const anchor = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        const dir = e.deltaY < 0 ? 1.2 : 1 / 1.2;
        setZoom(state.zoom * dir, anchor);
      }, { passive: false });
    }

    if (els.viewport) {
      let panning = false;
      let sx = 0, sy = 0, ox = 0, oy = 0;
      els.viewport.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        if (!state.currentFileId) return;
        if (e.target.closest(".bbox") || e.target.closest(".bbox__card")) return;
        panning = true;
        sx = e.clientX; sy = e.clientY;
        ox = state.panX; oy = state.panY;
        els.viewport.classList.add("is-panning");
        els.viewport.setPointerCapture(e.pointerId);
      });
      els.viewport.addEventListener("pointermove", (e) => {
        if (!panning) return;
        state.panX = ox + (e.clientX - sx);
        state.panY = oy + (e.clientY - sy);
        applyZoom();
      });
      const end = (e) => {
        if (!panning) return;
        panning = false;
        els.viewport.classList.remove("is-panning");
        if (e && els.viewport.hasPointerCapture && els.viewport.hasPointerCapture(e.pointerId)) {
          els.viewport.releasePointerCapture(e.pointerId);
        }
      };
      els.viewport.addEventListener("pointerup", end);
      els.viewport.addEventListener("pointercancel", end);
      els.viewport.addEventListener("dblclick", () => {
        if (state.currentFileId) resetZoom();
      });
    }

    // Keyboard: close active card, reset zoom, etc.
    window.addEventListener("keydown", (e) => {
      const tag = e.target && e.target.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (e.key === "Escape") {
        els.stage.classList.remove("is-drag");
        if (state.activeBboxId) setActiveBbox(null);
      } else if (e.key === "0" && state.currentFileId) {
        resetZoom();
      } else if ((e.key === "+" || e.key === "=") && state.currentFileId) {
        setZoom(state.zoom * 1.25);
      } else if (e.key === "-" && state.currentFileId) {
        setZoom(state.zoom / 1.25);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    connect();
    setColophon("ready · drop a PCB image to begin");
  });
})();
