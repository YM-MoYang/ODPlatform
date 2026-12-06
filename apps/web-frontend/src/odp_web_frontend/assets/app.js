import { detectImage } from "./api.js";
import { computePlacements, getColor, getColorByLabel } from "./layout.js";
import { loadSettings, saveSettings, pushHistory } from "./storage.js";
import { getProfileOrFirst, DEFAULT_PROFILE_ID } from "./profiles.js";
import {
  bindHistoryEvents,
  viewAbout,
  viewDashboard,
  viewDetect,
  viewHistory,
  viewSettings,
  viewStream,
} from "./views.js";

const DEFAULT_SETTINGS = {
  baseUrl: "http://localhost:8000",
  useMock: false,
  taskType: DEFAULT_PROFILE_ID,
  timeoutMs: 20000,
  labelMapping: "",
};

let routeCleanup = null;

function getSettings() {
  return { ...DEFAULT_SETTINGS, ...(loadSettings() ?? {}) };
}

function setActiveNav(route) {
  document.querySelectorAll(".nav__item").forEach((a) => {
    a.classList.toggle("is-active", a.dataset.route === route);
  });
}

function setTopbar(title, subtitle) {
  const t = document.getElementById("page-title");
  const s = document.getElementById("page-subtitle");
  if (t) t.textContent = title;
  if (s) s.textContent = subtitle;
}

function setSidebarConnection(settings) {
  const el = document.getElementById("sidebar-connection");
  if (!el) return;
  el.textContent = settings.useMock || !settings.baseUrl ? "Mock" : settings.baseUrl;
}

function toast(title, message) {
  const root = document.getElementById("toast-root");
  if (!root) return;
  const el = document.createElement("div");
  el.className = "toast";
  el.innerHTML = `<div class="toast__t"></div><div class="toast__m"></div>`;
  el.querySelector(".toast__t").textContent = title;
  el.querySelector(".toast__m").textContent = message;
  root.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

function parseRoute() {
  const hash = window.location.hash || "#/dashboard";
  const m = hash.match(/^#\/([a-z-]+)/i);
  return (m?.[1] ?? "dashboard").toLowerCase();
}

function safeJsonParse(text) {
  try {
    if (!text?.trim()) return null;
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function formatScore(x) {
  return typeof x === "number" ? x.toFixed(3) : "—";
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function setPill(el, text, kind = "ok") {
  if (!el) return;
  el.textContent = text;
  el.classList.remove("pill--ok", "pill--warn", "pill--bad");
  el.classList.add(kind === "bad" ? "pill--bad" : kind === "warn" ? "pill--warn" : "pill--ok");
}

function normalizeDetections(result) {
  return (result?.detections ?? []).map((d) => ({
    label: d.label,
    score: Number(d.score),
    box: Array.isArray(d.box) ? d.box : d.bbox,
  }));
}

function getSourceSize(source) {
  return {
    width: source?.naturalWidth ?? source?.videoWidth ?? source?.width ?? 0,
    height: source?.naturalHeight ?? source?.videoHeight ?? source?.height ?? 0,
  };
}

function prepareCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const cssWidth = rect.width || canvas.width || 1;
  const cssHeight = rect.height || canvas.height || 1;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(cssWidth * dpr));
  canvas.height = Math.max(1, Math.round(cssHeight * dpr));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: cssWidth, height: cssHeight };
}

function roundRect(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

function drawPlaceholder(ctx, width, height, title, subtitle) {
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "rgba(255,255,255,0.04)";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "rgba(255,255,255,0.88)";
  ctx.font = "600 18px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(title, width / 2, height / 2 - 6);
  ctx.fillStyle = "rgba(255,255,255,0.55)";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(subtitle, width / 2, height / 2 + 18);
}

function renderMediaCanvas({ canvas, source, detections = [], state, labelTextFn, placeholder, drawMode = "full" }) {
  const { ctx, width, height } = prepareCanvas(canvas);
  ctx.clearRect(0, 0, width, height);

  const { width: sw, height: sh } = getSourceSize(source);
  if (!source || !sw || !sh) {
    state.__t = null;
    const [t1, t2] = placeholder ?? ["等待输入", "请选择图像、视频或摄像头"];
    drawPlaceholder(ctx, width, height, t1, t2);
    return;
  }

  const baseScale = Math.min(width / sw, height / sh);
  const scale = baseScale * state.zoom;
  const dw = sw * scale;
  const dh = sh * scale;
  const dx = (width - dw) / 2 + state.panX;
  const dy = (height - dh) / 2 + state.panY;
  state.__t = { width, height, sw, sh, baseScale, scale, dx, dy };

  ctx.drawImage(source, dx, dy, dw, dh);

  if (!detections || !detections.length) return;

  // ── 布局引擎：碰撞检测 + 智能标签定位 ──
  const layoutFontSize = Math.max(10, Math.round(13 * state.zoom));
  const layoutLineWidth = Math.max(1, Math.round(2 * state.zoom));

  // 将检测框变换到 canvas 坐标空间
  const canvasDets = detections
    .filter((d) => Array.isArray(d.box) && d.box.length >= 4)
    .map((d) => {
      const [x1, y1, x2, y2] = d.box;
      return {
        label: labelTextFn(d),
        score: d.score,
        box: [
          dx + x1 * scale,
          dy + y1 * scale,
          dx + x2 * scale,
          dy + y2 * scale,
        ],
        class_id: d.class_id,
      };
    });

  const placements = computePlacements(canvasDets, ctx, { width, height }, {
    fontSize: layoutFontSize,
    lineWidth: layoutLineWidth,
  });

  // ── 绘制 ──
  ctx.lineWidth = layoutLineWidth;
  ctx.font = `${layoutFontSize}px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace`;

  placements.forEach((p) => {
    const { x1, y1, x2, y2 } = p.boxRect;
    const c = p.color;
    const r = layoutLineWidth * 3; // 圆角半径与线宽成比例

    // 检测框边框
    ctx.strokeStyle = `hsla(${c.h}, ${c.s}%, ${c.l}%, 0.92)`;
    roundRect(ctx, x1, y1, x2 - x1, y2 - y1, r);
    ctx.stroke();

    // 检测框半透明填充
    ctx.fillStyle = `hsla(${c.h}, ${c.s}%, ${c.l}%, 0.10)`;
    roundRect(ctx, x1, y1, x2 - x1, y2 - y1, r);
    ctx.fill();

    if (!p.shouldDraw) return; // 碰撞跳过标签
    if (drawMode === "legend") return; // 图例模式：只画框，标签走侧栏图例

    // 标签背景
    const lb = p.layout.box;
    ctx.fillStyle = `hsla(${c.h}, ${c.s}%, 42%, 0.82)`;
    roundRect(ctx, lb.x1, lb.y1, lb.x2 - lb.x1, lb.y2 - lb.y1, r);
    ctx.fill();

    // 标签文字
    ctx.fillStyle = "#ffffff";
    ctx.fillText(
      p.label,
      p.layout.textPos.x,
      p.layout.textPos.y + layoutFontSize * 0.78,
    );
  });
}

function renderDetectionsTable(tbody, detections, labelMap, useMappedLabel) {
  if (!tbody) return;
  if (!detections?.length) {
    tbody.innerHTML = `<tr><td colspan="3" class="muted">未检测到目标</td></tr>`;
    return;
  }
  tbody.innerHTML = detections
    .map((d) => {
      const label = useMappedLabel ? (labelMap?.[d.label] ?? d.label) : d.label;
      const box = d.box.map((v) => Math.round(v)).join(",");
      return `<tr>
        <td>${escapeHtml(label)}</td>
        <td class="mono">${formatScore(d.score)}</td>
        <td class="mono">[${box}]</td>
      </tr>`;
    })
    .join("");
}

function addListener(disposers, target, type, handler, options) {
  target.addEventListener(type, handler, options);
  disposers.push(() => target.removeEventListener(type, handler, options));
}

function createViewportState() {
  return { zoom: 1, panX: 0, panY: 0, dragging: false, lastX: 0, lastY: 0, __t: null };
}

function bindViewportControls({ prefix, canvas, state, render, disposers }) {
  const zoomValue = document.getElementById(`${prefix}-zoom-value`);
  const btnIn = document.getElementById(`${prefix}-zoom-in`);
  const btnOut = document.getElementById(`${prefix}-zoom-out`);
  const btnReset = document.getElementById(`${prefix}-zoom-reset`);

  const refreshLabels = () => {
    if (zoomValue) zoomValue.textContent = `${Math.round(state.zoom * 100)}%`;
  };

  const setZoom = (nextZoom) => {
    state.zoom = Math.max(1, Math.min(4, Number(nextZoom.toFixed(2))));
    if (state.zoom === 1) {
      state.panX = 0;
      state.panY = 0;
    }
    refreshLabels();
    render();
  };

  refreshLabels();

  if (btnIn) addListener(disposers, btnIn, "click", () => setZoom(state.zoom + 0.2));
  if (btnOut) addListener(disposers, btnOut, "click", () => setZoom(state.zoom - 0.2));
  if (btnReset) {
    addListener(disposers, btnReset, "click", () => {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      refreshLabels();
      render();
    });
  }

  addListener(disposers, canvas, "wheel", (e) => {
    // 约束：必须 "滚轮 + 其他按键" 才缩放，避免与页面滚动冲突
    if (!(e.ctrlKey || e.metaKey)) return;
    e.preventDefault();

    const t = state.__t;
    const nextZoom = Math.max(1, Math.min(4, Number((state.zoom + (e.deltaY < 0 ? 0.15 : -0.15)).toFixed(2))));
    if (!t) {
      setZoom(nextZoom);
      return;
    }

    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // 鼠标所在位置对应的"源坐标"（像素）
    const sx = (mx - t.dx) / t.scale;
    const sy = (my - t.dy) / t.scale;

    // 以鼠标为锚点重新计算 pan
    const newScale = t.baseScale * nextZoom;
    const newDw = t.sw * newScale;
    const newDh = t.sh * newScale;
    const newDx = mx - sx * newScale;
    const newDy = my - sy * newScale;

    state.zoom = nextZoom;
    state.panX = newDx - (t.width - newDw) / 2;
    state.panY = newDy - (t.height - newDh) / 2;
    refreshLabels();
    render();
  }, { passive: false });

  addListener(disposers, canvas, "mousedown", (e) => {
    state.dragging = true;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
    canvas.classList.add("is-dragging");
  });

  addListener(disposers, window, "mousemove", (e) => {
    if (!state.dragging || state.zoom <= 1) return;
    state.panX += e.clientX - state.lastX;
    state.panY += e.clientY - state.lastY;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
    render();
  });

  addListener(disposers, window, "mouseup", () => {
    state.dragging = false;
    canvas.classList.remove("is-dragging");
  });

  addListener(disposers, window, "resize", render);
}

function bindDetectView(settings) {
  const disposers = [];
  const pillMode = document.getElementById("pill-mode");
  const pillStatus = document.getElementById("pill-status");
  const pillSummary = document.getElementById("pill-summary");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const btnPick = document.getElementById("btn-pick");
  const btnRun = document.getElementById("btn-run");
  const btnDownload = document.getElementById("btn-download");
  const shell = document.getElementById("detect-preview-shell");
  const canvas = document.getElementById("detect-canvas");
  const form = document.getElementById("infer-form");
  const tbody = document.getElementById("result-tbody");

  pillMode.textContent = settings.useMock || !settings.baseUrl ? "Mock 推理" : "真实后端";

  // ── 任务配置 ──
  let currentProfile = getProfileOrFirst(settings.taskType);
  const userLabelMap = safeJsonParse(settings.labelMapping) ?? {};

  function getEffectiveLabelMap() {
    return { ...currentProfile.labelMapping, ...userLabelMap };
  }

  function applyDetectProfile(profile) {
    currentProfile = profile;
    if (form.model) form.model.value = profile.model;
    if (form.conf) form.conf.value = profile.conf;
    if (form.iou) form.iou.value = profile.iou;
  }
  applyDetectProfile(currentProfile);

  const viewport = createViewportState();
  let currentFile = null;
  let currentImage = null;
  let currentObjectUrl = "";
  let lastResult = null;
  let labelMap = getEffectiveLabelMap();

  const labelTextFn = () => {
    const useMappedLabel = String(form.showLabels.value || "mapped") !== "raw";
    return (d) => (useMappedLabel ? (labelMap?.[d.label] ?? d.label) : d.label);
  };

  const render = () => {
    renderMediaCanvas({
      canvas,
      source: currentImage,
      detections: lastResult?.detections ?? [],
      state: viewport,
      labelTextFn: labelTextFn(),
      placeholder: ["等待图片输入", "点击或拖拽图片到工作区"],
    });
  };

  bindViewportControls({ prefix: "detect", canvas, state: viewport, render, disposers });

  const updateButtons = () => {
    btnRun.disabled = !currentFile;
    btnDownload.disabled = !lastResult;
  };

  async function pickFile(file) {
    if (!file) return;
    currentFile = file;
    lastResult = null;
    if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
    currentObjectUrl = URL.createObjectURL(file);
    currentImage = new Image();
    currentImage.src = currentObjectUrl;
    await new Promise((resolve) => {
      currentImage.onload = () => resolve();
      currentImage.onerror = () => resolve();
    });
    viewport.zoom = 1;
    viewport.panX = 0;
    viewport.panY = 0;
    setPill(pillStatus, "已选择图片", "ok");
    pillSummary.textContent = "—";
    renderDetectionsTable(tbody, [], labelMap, true);
    render();
    updateButtons();
    toast("已加载", `文件：${file.name}`);
  }

  addListener(disposers, btnPick, "click", () => fileInput.click());
  addListener(disposers, fileInput, "change", () => pickFile(fileInput.files?.[0] ?? null));
  addListener(disposers, dropzone, "click", (e) => {
    if (e.target === btnPick) return;
    fileInput.click();
  });
  addListener(disposers, dropzone, "dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  addListener(disposers, dropzone, "dragleave", () => dropzone.classList.remove("is-dragover"));
  addListener(disposers, dropzone, "drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    const f = e.dataTransfer?.files?.[0];
    if (f) pickFile(f);
  });

  addListener(disposers, form.showLabels, "change", render);

  // ── 任务类型切换 ──
  const taskSwitch = document.getElementById("detect-task-switch");
  if (taskSwitch) {
    taskSwitch.querySelectorAll(".segment__item").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.task === currentProfile.id);
    });
    addListener(disposers, taskSwitch, "click", (e) => {
      const btn = e.target.closest("[data-task]");
      if (!btn) return;
      const taskId = btn.dataset.task;
      const profile = getProfileOrFirst(taskId);
      if (!profile || profile.id === currentProfile.id) return;
      applyDetectProfile(profile);
      labelMap = getEffectiveLabelMap();
      taskSwitch.querySelectorAll(".segment__item").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.task === taskId);
      });
      settings.taskType = taskId;
    });
  }

  addListener(disposers, btnRun, "click", async () => {
    if (!currentFile || !currentImage) return;
    const conf = Number(form.conf.value);
    const iou = Number(form.iou.value);
    const model = String(form.model.value || "").trim();
    const useMappedLabel = String(form.showLabels.value || "mapped") !== "raw";

    setPill(pillStatus, "推理中…", "warn");
    btnRun.disabled = true;
    try {
      const meta = { width: currentImage.naturalWidth, height: currentImage.naturalHeight };
      const result = await detectImage(currentFile, { conf, iou, model, taskType: currentProfile.id }, settings, meta);
      const dets = normalizeDetections(result);
      lastResult = { ...result, detections: dets };
      renderDetectionsTable(tbody, dets, labelMap, useMappedLabel);
      render();
      setPill(pillStatus, "推理完成", "ok");
      setPill(pillSummary, `${dets.length} 个目标 · ${result.elapsed_ms ?? "—"}ms`, dets.length ? "ok" : "warn");

      const engine = result.engine || (settings.useMock || !settings.baseUrl ? "mock" : "backend");
      pushHistory({
        ts: Date.now(),
        taskType: "图像检测",
        filename: currentFile.name,
        engine,
        params: { conf, iou, model, taskType: currentProfile.id },
        result: lastResult,
      });
      toast("完成", `检测到 ${dets.length} 个目标`);
    } catch (err) {
      setPill(pillStatus, "失败", "bad");
      toast("推理失败", err?.message || "未知错误");
    } finally {
      updateButtons();
    }
  });

  addListener(disposers, btnDownload, "click", () => {
    if (!lastResult || !currentImage) return;
    const out = document.createElement("canvas");
    out.width = currentImage.naturalWidth;
    out.height = currentImage.naturalHeight;
    renderMediaCanvas({
      canvas: out,
      source: currentImage,
      detections: lastResult.detections,
      state: { zoom: 1, panX: 0, panY: 0, __t: null },
      labelTextFn: (d) => labelMap?.[d.label] ?? d.label,
    });
    out.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement("a");
      const ts = new Date().toISOString().replace(/[:.]/g, "-");
      a.download = `odp_annotated_${ts}.png`;
      a.href = URL.createObjectURL(blob);
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
  });

  render();
  updateButtons();

  return () => {
    disposers.forEach((fn) => fn());
    if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
  };
}

function bindStreamView(settings) {
  const disposers = [];
  const videoEl = document.getElementById("stream-video");
  const canvas = document.getElementById("stream-canvas");
  const sourceSwitch = document.getElementById("stream-source-switch");
  const videoPanel = document.getElementById("stream-video-panel");
  const cameraPanel = document.getElementById("stream-camera-panel");
  const videoDropzone = document.getElementById("video-dropzone");
  const videoFileInput = document.getElementById("video-file-input");
  const btnPickVideo = document.getElementById("btn-pick-video");
  const btnToggleVideo = document.getElementById("btn-toggle-video");
  const btnStartCamera = document.getElementById("btn-start-camera");
  const btnStopCamera = document.getElementById("btn-stop-camera");
  const btnStartInfer = document.getElementById("btn-start-stream-infer");
  const btnStopInfer = document.getElementById("btn-stop-stream-infer");
  const pillMode = document.getElementById("stream-mode-pill");
  const pillStatus = document.getElementById("stream-status-pill");
  const pillSummary = document.getElementById("stream-summary-pill");
  const tbody = document.getElementById("stream-result-tbody");
  const form = document.getElementById("stream-form");
  const shotModeRow = document.getElementById("shot-mode-row");
  const shotModeLabel = document.getElementById("shot-mode-label");
  const shotModeHelp = document.getElementById("shot-mode-help");
  const legendCard = document.getElementById("stream-legend-card");
  const legendBody = document.getElementById("stream-legend-body");
  const legendPill = document.getElementById("stream-legend-pill");
  const legendTotal = document.getElementById("stream-legend-total");
  const tableCard = document.getElementById("stream-table-card");

  // ── 任务配置 ──
  let currentProfile = getProfileOrFirst(settings.taskType);
  const userLabelMap = safeJsonParse(settings.labelMapping) ?? {};

  function getEffectiveLabelMap() {
    return { ...currentProfile.labelMapping, ...userLabelMap };
  }

  function applyStreamProfile(profile) {
    currentProfile = profile;
    if (form.model) form.model.value = profile.model;
    if (form.conf) form.conf.value = profile.conf;
    if (form.iou) form.iou.value = profile.iou;
  }
  applyStreamProfile(currentProfile);

  const viewport = createViewportState();
  let labelMap = getEffectiveLabelMap();

  let currentSource = "video";
  let videoObjectUrl = "";
  let mediaStream = null;
  let currentVideoFile = null;
  let lastResult = null;
  let rafId = 0;
  let detectTimer = 0;
  let inferRunning = false;
  let detectBusy = false;
  let videoPaused = false;
  let sessionStart = 0;
  let sessionLabel = "";

  const labelTextFn = () => {
    const useMappedLabel = String(form.showLabels.value || "mapped") !== "raw";
    const lm = labelMap;
    return (d) => (useMappedLabel ? (lm[d.label] ?? d.label) : d.label);
  };

  const mediaReady = () => videoEl.readyState >= 2 && videoEl.videoWidth > 0 && videoEl.videoHeight > 0;

  // ── 绘制模式 ──
  const getDrawMode = () => String(form.drawMode?.value || "legend");

  // ── 图例渲染（侧栏 HTML 图例面板，移植自 Python BeautifyVisualizer._draw_legend_panel）──
  function renderStreamLegend(detections, useMappedLabel) {
    if (!legendBody || !legendPill || !legendTotal) return;

    const lm = labelMap;

    // 按显示名统计各类别计数
    const stats = new Map(); // displayName → { count, color }
    for (const d of detections) {
      const displayName = useMappedLabel ? (lm[d.label] ?? d.label) : d.label;
      const entry = stats.get(displayName);
      if (entry) {
        entry.count++;
      } else {
        // 颜色：优先 class_id 色板，回退到 label 哈希
        let hsl;
        if (d.class_id !== undefined && d.class_id !== null && d.class_id >= 0) {
          hsl = getColor(d.class_id);
        } else {
          hsl = getColorByLabel(d.label || "unknown");
        }
        stats.set(displayName, { count: 1, hsl });
      }
    }

    // 按计数降序排列
    const sorted = [...stats.entries()].sort((a, b) => b[1].count - a[1].count);
    const total = detections.length;

    // 渲染图例条目
    if (sorted.length === 0) {
      legendBody.innerHTML = `<span class="muted">当前帧未检测到目标</span>`;
    } else {
      legendBody.innerHTML = sorted
        .map(([name, { count, hsl }]) => {
          const bg = `hsla(${hsl.h}, ${hsl.s}%, ${hsl.l}%, 0.85)`;
          return `
            <div style="display:inline-flex;align-items:center;gap:6px;background:rgba(255,255,255,0.06);border-radius:8px;padding:5px 10px">
              <span style="display:inline-block;width:14px;height:14px;border-radius:3px;background:${bg};flex-shrink:0"></span>
              <span style="font-size:13px;font-weight:600">${escapeHtml(name)}</span>
              <span style="font-size:12px;color:var(--muted)">${count}</span>
            </div>`;
        })
        .join("");
    }

    legendPill.textContent = `${sorted.length} 类`;
    legendTotal.textContent = `总计: ${total}`;
  }

  // ── 图例/表格卡片显隐 ──
  function updateLegendVisibility() {
    const mode = getDrawMode();
    if (legendCard) {
      legendCard.style.display = (mode === "legend" || mode === "both") ? "" : "none";
    }
    if (tableCard) {
      tableCard.style.display = (mode === "full" || mode === "both") ? "" : "none";
    }
  }

  const render = () => {
    renderMediaCanvas({
      canvas,
      source: mediaReady() ? videoEl : null,
      detections: lastResult?.detections ?? [],
      state: viewport,
      labelTextFn: labelTextFn(),
      drawMode: getDrawMode(),
      placeholder: [currentSource === "video" ? "等待视频输入" : "等待摄像头开启", currentSource === "video" ? "请选择本地视频文件" : '点击启动摄像头授权访问'],
    });
  };

  bindViewportControls({ prefix: "stream", canvas, state: viewport, render, disposers });

  function updateButtons() {
    const ready = mediaReady();
    btnStartInfer.disabled = !ready || inferRunning;
    btnStopInfer.disabled = !inferRunning;
    btnStopCamera.disabled = !mediaStream;
    if (btnToggleVideo) {
      btnToggleVideo.disabled = !(currentSource === "video" && currentVideoFile && ready);
      btnToggleVideo.textContent = videoPaused ? "继续" : "暂停";
    }
  }

  function setSourceMode(next) {
    currentSource = next;
    sourceSwitch.querySelectorAll(".segment__item").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.source === next);
    });
    videoPanel.style.display = next === "video" ? "" : "none";
    cameraPanel.style.display = next === "camera" ? "" : "none";
    if (shotModeRow) shotModeRow.style.display = "";
    if (shotModeLabel) shotModeLabel.textContent = next === "video" ? "视频机位" : "摄像头机位";
    if (shotModeHelp) {
      shotModeHelp.textContent =
        next === "video"
          ? "用于标记视频来源是固定机位还是运动机位。该参数会随请求传给后端，便于后续做稳像、镜头运动分析与跟踪等策略扩展。"
          : "用于标记摄像头是固定机位还是运动机位。该参数会随请求传给后端，便于后续做稳像、补偿、运动建模与跟踪等策略扩展。";
    }
    lastResult = null;
    videoPaused = false;
    setPill(pillMode, next === "video" ? "视频文件" : "摄像头实时", "ok");
    setPill(pillStatus, "等待输入源", "warn");
    pillSummary.textContent = "—";
    renderDetectionsTable(tbody, [], labelMap, true);
    renderStreamLegend([], false);
    render();
    updateButtons();
  }

  function stopRenderLoop() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
  }

  function startRenderLoop() {
    if (rafId) return;
    const loop = () => {
      render();
      if (mediaReady() || mediaStream) {
        rafId = requestAnimationFrame(loop);
      } else {
        rafId = 0;
      }
    };
    rafId = requestAnimationFrame(loop);
  }

  function stopInference(saveHistory = true) {
    inferRunning = false;
    detectBusy = false;
    if (detectTimer) clearTimeout(detectTimer);
    detectTimer = 0;
    if (saveHistory && sessionStart && lastResult) {
      pushHistory({
        ts: Date.now(),
        taskType: currentSource === "video" ? "视频推理" : "实时推理",
        filename: sessionLabel || (currentSource === "video" ? "本地视频" : "默认摄像头"),
        engine: lastResult.engine || (settings.useMock || !settings.baseUrl ? "mock" : "backend"),
        params: {
          conf: Number(form.conf.value),
          iou: Number(form.iou.value),
          model: String(form.model.value || "").trim(),
          taskType: currentProfile.id,
        },
        result: lastResult,
      });
    }
    sessionStart = 0;
    setPill(pillStatus, mediaReady() ? "输入源已就绪" : "等待输入源", mediaReady() ? "ok" : "warn");
    updateButtons();
  }

  function stopMedia() {
    stopInference(false);
    stopRenderLoop();
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    videoEl.pause();
    videoEl.srcObject = null;
    videoEl.removeAttribute("src");
    videoEl.load();
    if (videoObjectUrl) {
      URL.revokeObjectURL(videoObjectUrl);
      videoObjectUrl = "";
    }
    currentVideoFile = null;
    lastResult = null;
    videoPaused = false;
    renderDetectionsTable(tbody, [], labelMap, true);
    renderStreamLegend([], false);
    render();
    updateButtons();
  }

  async function loadVideoFile(file) {
    if (!file) return;
    stopMedia();
    currentVideoFile = file;
    sessionLabel = file.name;
    videoObjectUrl = URL.createObjectURL(file);
    videoEl.src = videoObjectUrl;
    videoEl.loop = true;
    videoEl.muted = true;
    try {
      await videoEl.play();
      videoPaused = false;
    } catch {
      // 某些浏览器会要求再次用户交互，这里不阻断使用
    }
    setPill(pillStatus, "视频已加载", "ok");
    startRenderLoop();
    updateButtons();
    toast("已加载", `视频：${file.name}`);
  }

  async function startCamera() {
    console.log("[DEBUG] startCamera 被调用");
    try {
      console.log("[DEBUG] 调用 stopMedia...");
      stopMedia();
      console.log("[DEBUG] stopMedia 完成, 请求摄像头...");
      mediaStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      console.log("[DEBUG] getUserMedia 成功, tracks:", mediaStream.getTracks().length);
      sessionLabel = "默认摄像头";
      videoEl.srcObject = mediaStream;
      console.log("[DEBUG] 开始播放...");
      await videoEl.play();
      console.log("[DEBUG] 播放成功");
      setPill(pillStatus, "摄像头已连接", "ok");
      startRenderLoop();
      updateButtons();
      toast("已连接", "摄像头已开始采集");
    } catch (err) {
      console.error("[DEBUG] startCamera 失败:", err.name, err.message);
      setPill(pillStatus, "摄像头连接失败", "bad");
      toast("摄像头失败", err?.message || "无法访问摄像头");
    }
  }

  async function captureFrameFile() {
    const { width, height } = getSourceSize(videoEl);
    const off = document.createElement("canvas");
    off.width = width;
    off.height = height;
    off.getContext("2d").drawImage(videoEl, 0, 0, width, height);
    const blob = await new Promise((resolve) => off.toBlob(resolve, "image/jpeg", 0.92));
    return new File([blob], "frame.jpg", { type: "image/jpeg" });
  }

  async function detectTick() {
    if (!inferRunning) return;
    const interval = Math.max(150, Number(form.interval.value || 800));
    if (!mediaReady() || detectBusy) {
      detectTimer = setTimeout(detectTick, interval);
      return;
    }
    if (currentSource === "video" && videoPaused) {
      detectTimer = setTimeout(detectTick, interval);
      return;
    }

    detectBusy = true;
    try {
      const file = await captureFrameFile();
      const meta = { width: videoEl.videoWidth, height: videoEl.videoHeight };
      const sourceType = currentSource === "video" ? "video" : "camera";
      const shotMode = String(form.shotMode?.value || "fixed");
      const result = await detectImage(
        file,
        {
          conf: Number(form.conf.value),
          iou: Number(form.iou.value),
          model: String(form.model.value || "").trim(),
          taskType: currentProfile.id,
          sourceType,
          shotMode,
        },
        settings,
        meta,
      );

      const dets = normalizeDetections(result);
      lastResult = { ...result, detections: dets };
      const useMappedLabel = String(form.showLabels.value || "mapped") !== "raw";
      renderDetectionsTable(tbody, dets, labelMap, useMappedLabel);
      render();
      renderStreamLegend(dets, useMappedLabel);
      setPill(pillStatus, "推理进行中", "ok");
      setPill(pillSummary, `${dets.length} 个目标 · ${result.elapsed_ms ?? "—"}ms`, dets.length ? "ok" : "warn");
    } catch (err) {
      setPill(pillStatus, "推理失败", "bad");
      toast("流推理失败", err?.message || "未知错误");
    } finally {
      detectBusy = false;
      if (inferRunning) detectTimer = setTimeout(detectTick, interval);
    }
  }

  addListener(disposers, sourceSwitch, "click", (e) => {
    const btn = e.target.closest("[data-source]");
    if (!btn) return;
    stopMedia();
    setSourceMode(btn.dataset.source);
  });

  addListener(disposers, btnPickVideo, "click", () => videoFileInput.click());
  if (btnToggleVideo) {
    addListener(disposers, btnToggleVideo, "click", async () => {
      if (currentSource !== "video" || !mediaReady()) return;
      if (videoEl.paused) {
        try {
          await videoEl.play();
          videoPaused = false;
          setPill(pillStatus, inferRunning ? "推理进行中" : "输入源已就绪", "ok");
        } catch (err) {
          toast("播放失败", err?.message || "无法继续播放视频");
        }
      } else {
        videoEl.pause();
        videoPaused = true;
        setPill(pillStatus, "视频已暂停", "warn");
      }
      updateButtons();
    });
  }
  addListener(disposers, videoFileInput, "change", () => loadVideoFile(videoFileInput.files?.[0] ?? null));
  addListener(disposers, videoDropzone, "click", (e) => {
    if (e.target === btnPickVideo) return;
    videoFileInput.click();
  });
  addListener(disposers, videoDropzone, "dragover", (e) => {
    e.preventDefault();
    videoDropzone.classList.add("is-dragover");
  });
  addListener(disposers, videoDropzone, "dragleave", () => videoDropzone.classList.remove("is-dragover"));
  addListener(disposers, videoDropzone, "drop", (e) => {
    e.preventDefault();
    videoDropzone.classList.remove("is-dragover");
    const f = e.dataTransfer?.files?.[0];
    if (f) loadVideoFile(f);
  });

  addListener(disposers, btnStartCamera, "click", startCamera);
  addListener(disposers, btnStopCamera, "click", () => {
    stopMedia();
    setPill(pillStatus, "摄像头已关闭", "warn");
  });

  addListener(disposers, btnStartInfer, "click", () => {
    if (!mediaReady()) return;
    inferRunning = true;
    sessionStart = Date.now();
    setPill(pillStatus, "推理启动中…", "warn");
    updateButtons();
    startRenderLoop();
    detectTick();
  });

  addListener(disposers, btnStopInfer, "click", () => {
    stopInference(true);
    toast("已停止", "流推理已停止，并已写入历史记录");
  });

  addListener(disposers, form.showLabels, "change", render);

  addListener(disposers, form.drawMode, "change", () => {
    updateLegendVisibility();
    render();
  });

  // ── 任务类型切换 ──
  const streamTaskSwitch = document.getElementById("stream-task-switch");
  if (streamTaskSwitch) {
    streamTaskSwitch.querySelectorAll(".segment__item").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.task === currentProfile.id);
    });
    addListener(disposers, streamTaskSwitch, "click", (e) => {
      const btn = e.target.closest("[data-task]");
      if (!btn) return;
      const taskId = btn.dataset.task;
      const profile = getProfileOrFirst(taskId);
      if (!profile || profile.id === currentProfile.id) return;
      applyStreamProfile(profile);
      labelMap = getEffectiveLabelMap();
      streamTaskSwitch.querySelectorAll(".segment__item").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.task === taskId);
      });
      settings.taskType = taskId;
    });
  }

  addListener(disposers, videoEl, "loadeddata", () => {
    updateButtons();
    render();
    startRenderLoop();
  });
  addListener(disposers, videoEl, "ended", () => stopInference(true));

  setSourceMode("video");
  updateLegendVisibility();
  render();

  return () => {
    disposers.forEach((fn) => fn());
    stopMedia();
  };
}

function mount(route) {
  if (routeCleanup) {
    routeCleanup();
    routeCleanup = null;
  }

  const settings = getSettings();
  setSidebarConnection(settings);

  const root = document.getElementById("view-root");
  if (!root) return;

  if (route === "detect") {
    setActiveNav("detect");
    setTopbar("图像检测", "上传图片并进行目标检测推理");
    root.innerHTML = viewDetect();
    routeCleanup = bindDetectView(settings);
    return;
  }

  if (route === "stream") {
    setActiveNav("stream");
    setTopbar("视频 / 实时推理", "视频文件与摄像头实时流统一入口");
    root.innerHTML = viewStream();
    routeCleanup = bindStreamView(settings);
    return;
  }

  if (route === "history") {
    setActiveNav("history");
    setTopbar("历史记录", "本地保存最近检测任务记录");
    root.innerHTML = viewHistory();
    bindHistoryEvents({ toast });
    return;
  }

  if (route === "settings") {
    setActiveNav("settings");
    setTopbar("设置", "连接后端、超时与标签映射");
    root.innerHTML = viewSettings({ settings });
    bindSettingsView(settings);
    return;
  }

  if (route === "about") {
    setActiveNav("about");
    setTopbar("关于", "已实现能力与未来可拓展方向");
    root.innerHTML = viewAbout();
    return;
  }

  setActiveNav("dashboard");
  setTopbar("概览", "平台状态与接口约定");
  root.innerHTML = viewDashboard({ settings });
  bindDashboardView();
}

function bindDashboardView() {
  const el = document.getElementById("dashboard-last-run");
  if (!el) return;
  try {
    const hist = JSON.parse(localStorage.getItem("odp_web_history_v1") || "[]");
    if (hist?.length) {
      const h = hist[0];
      const t = new Date(h.ts).toLocaleString();
      el.textContent = `${t} · ${h.taskType ?? "图像检测"} · ${h.filename ?? "—"}`;
    } else {
      el.textContent = "—";
    }
  } catch {
    el.textContent = "—";
  }
}

function bindSettingsView(prevSettings) {
  const form = document.getElementById("settings-form");
  const btnSave = document.getElementById("btn-settings-save");
  const btnReset = document.getElementById("btn-settings-reset");
  if (!form || !btnSave || !btnReset) return;

  btnReset.addEventListener("click", () => {
    saveSettings(DEFAULT_SETTINGS);
    toast("已恢复默认", "将使用 Mock 模式");
    window.location.hash = "#/settings";
  });

  btnSave.addEventListener("click", () => {
    const baseUrl = String(form.baseUrl.value || "").trim();
    const useMock = String(form.useMock.value) === "true";
    const taskType = String(form.taskType?.value || DEFAULT_PROFILE_ID);
    const timeoutMs = Number(form.timeoutMs.value || 20000);
    const labelMapping = String(form.labelMapping.value || "").trim();

    if (labelMapping && !safeJsonParse(labelMapping)) {
      toast("保存失败", "标签映射必须是合法 JSON（例如：{\"person\":\"人员\"}）");
      return;
    }

    const next = { ...prevSettings, baseUrl, useMock, taskType, timeoutMs, labelMapping };
    saveSettings(next);
    toast("已保存", useMock || !baseUrl ? "当前为 Mock 模式" : `已连接：${baseUrl}`);
    mount(parseRoute());
  });
}

function bindGlobalButtons() {
  document.getElementById("btn-open-settings")?.addEventListener("click", () => {
    window.location.hash = "#/settings";
  });
  document.getElementById("btn-run-demo")?.addEventListener("click", () => {
    window.location.hash = "#/stream";
    toast("提示", '你可以在图像检测或视频/实时推理页面开始体验');
  });
  document.getElementById("btn-close-app")?.addEventListener("click", () => shutdownAndClose());
  document.getElementById("btn-overlay-close")?.addEventListener("click", () => shutdownAndClose({ closeOnly: true }));
  document.getElementById("btn-overlay-reload")?.addEventListener("click", () => window.location.reload());
}

window.addEventListener("hashchange", () => mount(parseRoute()));
window.addEventListener("beforeunload", () => {
  try {
    if (routeCleanup) routeCleanup();
  } catch {
    // ignore
  }
});
bindGlobalButtons();
mount(parseRoute());

// -----------------------------
// "关闭网页 + 关闭终端任务"的实现策略
// -----------------------------
async function shutdownAndClose({ closeOnly = false } = {}) {
  try {
    if (routeCleanup) {
      routeCleanup();
      routeCleanup = null;
    }
  } catch {
    // ignore
  }

  // 可选：如果使用 dev_server.py（带 /__shutdown__），这里会关闭终端里的服务进程
  if (!closeOnly) {
    try {
      await fetch("/__shutdown__", { method: "POST" });
    } catch {
      // 如果是 python http.server 或其他不支持的静态服务器，这里会失败（属正常）
    }
  }

  // 尝试关闭页面：只有通过脚本打开的窗口才一定允许关闭
  try {
    window.close();
  } catch {
    // ignore
  }

  toast("已停止", "已尝试停止任务并关闭页面（若浏览器阻止关闭，请手动关闭标签页）");
}

// 当终端/服务关闭时，页面会出现加载错误。这里做一个轻量"存活探测"，一旦检测到服务不可达：
// - 停止推理/摄像头等任务
// - 弹出提示层，避免持续报错
const HEALTH_URL = "/assets/app.js"; // 任意静态资源即可
let healthFail = 0;
setInterval(async () => {
  try {
    const r = await fetch(HEALTH_URL, { method: "HEAD", cache: "no-store" });
    if (r) healthFail = 0;
  } catch {
    healthFail += 1;
    if (healthFail >= 2) {
      healthFail = 0;
      try {
        if (routeCleanup) routeCleanup();
      } catch {
        // ignore
      }
      const overlay = document.getElementById("offline-overlay");
      if (overlay) overlay.hidden = false;
      try {
        window.close();
      } catch {
        // ignore
      }
    }
  }
}, 2500);
