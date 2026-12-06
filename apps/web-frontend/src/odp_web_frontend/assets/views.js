import { clearHistory, loadHistory } from "./storage.js";

export function viewDashboard({ settings }) {
  const connected = settings.useMock || !settings.baseUrl ? "Mock" : settings.baseUrl;
  return `
    <div class="grid">
      <div class="card">
        <div class="card__hd">
          <div class="card__title">系统概览</div>
          <span class="pill pill--ok">Web Console 就绪</span>
        </div>
        <div class="card__bd">
          <div class="help">
            ODPlatform 支持<strong>车辆检测</strong>（停车场场景）与<strong>通用目标检测</strong>（COCO 80 类）两种任务模式。
            在检测页面顶部可一键切换，模型与标签自动适配。下方为当前连接状态与最近任务。
          </div>
          <div class="spacer"></div>
          <div class="row">
            <div class="card" style="box-shadow:none">
              <div class="card__bd">
                <div class="muted" style="font-size:12px">连接模式</div>
                <div style="font-weight:900;font-size:18px;margin-top:6px">${escapeHtml(
                  connected,
                )}</div>
                <div class="help" style="margin-top:10px">
                  默认连接本地 8000 端口后端服务，可在"设置"中修改。
                </div>
              </div>
            </div>
            <div class="card" style="box-shadow:none">
              <div class="card__bd">
                <div class="muted" style="font-size:14px">最近一次任务</div>
                <div id="dashboard-last-run" style="font-weight:900;font-size:18px;margin-top:6px">—</div>
                <div class="help" style="margin-top:10px">
                  历史记录保存在浏览器本地（localStorage），不会上传到服务器。
                </div>
              </div>
            </div>
          </div>
        </div>
        <div class="card__ft">
          <a class="btn" href="#/detect">开始图像检测</a>
          <a class="btn btn--ghost" href="#/stream">视频/实时推理</a>
          <a class="btn btn--ghost" href="#/settings">配置连接</a>
        </div>
      </div>

      <div class="card">
        <div class="card__hd">
          <div class="card__title">接口约定</div>
          <span class="pill">v1 (建议)</span>
        </div>
        <div class="card__bd">
          <div class="help">未来 FastAPI 建议实现：</div>
          <div class="spacer"></div>
          <div class="help mono">
            POST /api/v1/infer/image<br/>
            multipart: image, conf, iou, model<br/>
            resp: {request_id, elapsed_ms, image_width, image_height, detections[]}
          </div>
        </div>
        <div class="card__ft">
          <a class="btn btn--ghost" href="#/about">查看已实现/未实现</a>
        </div>
      </div>
    </div>
  `;
}

export function viewAbout() {
  return `
    <div class="grid">
      <div class="card">
        <div class="card__hd">
          <div class="card__title">哪些已实现？</div>
        </div>
        <div class="card__bd">
          <div class="help">
            <div style="font-weight:800;margin-bottom:8px">核心引擎（已实现）</div>
            <div class="mono">apps/platform</div>
            <div class="help" style="margin-top:8px">
              已具备：数据转换（odp-transform）、数据质检（odp-validate）、训练（odp-train）、运行时配置生成（odp-gen-config）；
              推理子系统已有线程化流水线实现，但 CLI 入口 <span class="mono">odp-infer</span> 仍标注为"开发中/未注册"。
            </div>

            <div style="font-weight:800;margin:14px 0 8px">Web 前端（本次新增）</div>
            <div class="mono">apps/web-frontend</div>
            <div class="help" style="margin-top:8px">
              已提供：专业 UI（侧边栏+工作台）、图像检测、视频/摄像头实时推理入口、本地历史记录、连接设置、Mock 兜底（无后端亦可演示），以及统一的预览缩放能力（Ctrl/⌘+滚轮缩放 + 拖拽查看）。
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card__hd">
          <div class="card__title">哪些未实现？</div>
        </div>
        <div class="card__bd">
          <div class="help">
            <div style="font-weight:800;margin-bottom:8px">Web 后端（占位/待实现）</div>
            <div class="mono">apps/web-backend</div>
            <div class="help" style="margin-top:8px">
              需要将 <span class="mono">apps/platform</span> 的 Python API 封装成 FastAPI：
              推理接口、训练任务提交与状态查询、数据集管理与质检报告下载、模型与运行配置管理等。
            </div>

            <div style="font-weight:800;margin:14px 0 8px">可扩展方向（建议优先级）</div>
            <div class="help">
              1. 推理：批量/视频/摄像头的 Web 推理（SSE/WebSocket 推流、进度回调）。<br/>
              2. 训练：训练任务队列（Celery/RQ/内置进程池）、日志与指标实时可视化。<br/>
              3. 资产：数据集版本管理、模型注册表、审计快照检索与对比。<br/>
              4. 权限：多用户、项目隔离、鉴权与配额（GPU/并发）。<br/>
            </div>
          </div>
        </div>
        <div class="card__ft">
          <a class="btn" href="#/settings">去配置后端地址</a>
        </div>
      </div>
    </div>
  `;
}

export function viewHistory() {
  const hist = loadHistory();
  const rows = hist
    .map((h) => {
      const t = new Date(h.ts).toLocaleString();
      const detN = (h.result?.detections ?? []).length;
      const mode = h.engine ?? "unknown";
      const taskType = h.taskType ?? "图像";
      return `
        <tr>
          <td class="mono">${escapeHtml(t)}</td>
          <td>${escapeHtml(taskType)}</td>
          <td>${escapeHtml(h.filename || "—")}</td>
          <td class="mono">${escapeHtml(mode)}</td>
          <td class="mono">${detN}</td>
          <td class="mono">${escapeHtml(h.result?.elapsed_ms ?? "—")}</td>
        </tr>
      `;
    })
    .join("");

  return `
    <div class="card">
      <div class="card__hd">
        <div class="card__title">历史记录</div>
        <span class="pill">${hist.length} 条</span>
      </div>
      <div class="card__bd">
        <div class="help">仅保存最近 20 次任务到浏览器本地存储。</div>
        <div class="spacer"></div>
        <div style="overflow:auto;border:1px solid var(--border);border-radius:12px">
          <table class="table">
            <thead>
              <tr>
                <th>时间</th>
                <th>类型</th>
                <th>文件</th>
                <th>引擎</th>
                <th>检测数</th>
                <th>耗时(ms)</th>
              </tr>
            </thead>
            <tbody>
              ${rows || `<tr><td colspan="6" class="muted">暂无记录</td></tr>`}
            </tbody>
          </table>
        </div>
      </div>
      <div class="card__ft">
        <button class="btn btn--danger" id="btn-clear-history" type="button">清空历史</button>
      </div>
    </div>
  `;
}

export function bindHistoryEvents({ toast }) {
  const btn = document.getElementById("btn-clear-history");
  if (!btn) return;
  btn.addEventListener("click", () => {
    clearHistory();
    toast("已清空", "历史记录已从本地移除");
    window.location.hash = "#/history";
  });
}

export function viewSettings({ settings }) {
  const baseUrl = settings.baseUrl ?? "";
  const useMock = settings.useMock ?? true;
  const taskType = settings.taskType ?? "vehicle";
  const timeoutMs = settings.timeoutMs ?? 20000;
  const labelMapping = settings.labelMapping ?? "";

  return `
    <div class="grid">
      <div class="card">
        <div class="card__hd">
          <div class="card__title">连接设置</div>
          <span class="pill">${useMock || !baseUrl ? "Mock" : "Real API"}</span>
        </div>
        <div class="card__bd">
          <form id="settings-form" class="form">
            <div class="field">
              <label>Web API 基地址（示例：http://127.0.0.1:8000）</label>
              <input name="baseUrl" placeholder="留空则使用 Mock" value="${escapeAttr(baseUrl)}" />
              <div class="help">将自动拼接 <span class="mono">/api/v1/infer/image</span>。</div>
            </div>
            <div class="row">
              <div class="field">
                <label>默认任务类型</label>
                <select name="taskType">
                  <option value="vehicle" ${taskType === "vehicle" ? "selected" : ""}>🚗 车辆检测</option>
                  <option value="general" ${taskType === "general" ? "selected" : ""}>📦 通用检测</option>
                </select>
                <div class="help">新建检测/流推理页面时的默认任务。</div>
              </div>
              <div class="field">
                <label>模式</label>
                <select name="useMock">
                  <option value="true" ${useMock ? "selected" : ""}>Mock（推荐：当前无后端时）</option>
                  <option value="false" ${!useMock ? "selected" : ""}>真实后端</option>
                </select>
              </div>
            </div>
            <div class="row">
              <div class="field">
                <label>请求超时（毫秒）</label>
                <input name="timeoutMs" type="number" min="1000" step="500" value="${Number(timeoutMs)}" />
              </div>
            </div>
            <div class="field">
              <label>标签映射（JSON，可选，用于覆盖任务预设的中文标签）</label>
              <textarea name="labelMapping" spellcheck="false">${escapeHtml(labelMapping)}</textarea>
              <div class="help">前端仅用于展示，不会修改后端预测结果。</div>
            </div>
          </form>
        </div>
        <div class="card__ft">
          <button class="btn btn--ghost" id="btn-settings-reset" type="button">恢复默认</button>
          <button class="btn" id="btn-settings-save" type="button">保存</button>
        </div>
      </div>

      <div class="card">
        <div class="card__hd">
          <div class="card__title">建议的后端实现</div>
        </div>
        <div class="card__bd">
          <div class="help">
            Web 后端推荐用 FastAPI 包装 <span class="mono">apps/platform</span> 引擎能力：
            推理服务可直接调用 <span class="mono">inference/service.py</span>，并以 JSON 返回检测框。
          </div>
          <div class="spacer"></div>
          <div class="help">
            训练与数据流水线建议用异步任务：提交任务 → 查询状态/日志 → 下载产物（模型、报告、审计快照）。
          </div>
        </div>
        <div class="card__ft">
          <a class="btn btn--ghost" href="#/about">查看路线图</a>
        </div>
      </div>
    </div>
  `;
}

export function viewDetect() {
  return `
    <div class="grid">
      <div class="card">
        <div class="card__hd">
          <div class="card__title">图像输入</div>
          <span class="pill" id="pill-mode">—</span>
        </div>
        <div class="card__bd">
          <div class="dropzone" id="dropzone">
            <div class="dropzone__title">拖拽图片到此处</div>
            <div class="dropzone__meta">支持 JPG / PNG / BMP。也可以点击选择文件。检测结果会叠加到预览图上。</div>
            <input id="file-input" type="file" accept="image/*" style="display:none" />
            <button class="btn btn--ghost" id="btn-pick" type="button">选择图片</button>
          </div>

          <div class="spacer"></div>
          <div class="toolbar toolbar--wrap">
            <div class="toolbar__group">
              <span class="toolbar__label">局部缩放</span>
              <button class="btn btn--ghost btn--sm" id="detect-zoom-out" type="button">-</button>
              <button class="btn btn--ghost btn--sm" id="detect-zoom-reset" type="button">重置</button>
              <button class="btn btn--ghost btn--sm" id="detect-zoom-in" type="button">+</button>
              <span class="toolbar__value" id="detect-zoom-value">100%</span>
            </div>
          </div>
          <div class="preview preview--adaptive" id="detect-preview-shell">
            <canvas id="detect-canvas"></canvas>
          </div>
          <div class="help" style="margin-top:10px">
            提示：按住 <span class="mono">Ctrl/⌘</span> + 鼠标滚轮可在鼠标位置缩放；缩放后按住拖拽可平移查看局部区域。
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card__hd">
          <div class="card__title">推理参数</div>
          <span class="pill" id="pill-status">等待输入</span>
        </div>
        <div class="card__bd">
          <div class="segment" id="detect-task-switch">
            <button class="segment__item is-active" data-task="vehicle" type="button">🚗 车辆检测</button>
            <button class="segment__item" data-task="general" type="button">📦 通用检测</button>
          </div>
          <div class="spacer"></div>
          <form class="form" id="infer-form">
            <div class="row">
              <div class="field">
                <label>模型（按任务自动填充，可手动覆盖）</label>
                <input name="model" placeholder="例如：yolov8n.pt / best.pt" />
              </div>
              <div class="field">
                <label>置信度阈值 conf</label>
                <input name="conf" type="number" min="0" max="1" step="0.01" value="0.25" />
              </div>
            </div>
            <div class="row">
              <div class="field">
                <label>IOU 阈值 iou</label>
                <input name="iou" type="number" min="0" max="1" step="0.01" value="0.45" />
              </div>
              <div class="field">
                <label>显示</label>
                <select name="showLabels">
                  <option value="mapped" selected>优先中文映射</option>
                  <option value="raw">原始标签</option>
                </select>
              </div>
            </div>
          </form>

          <div class="spacer"></div>
          <div class="help">提示：当后端尚未接入时，可在"设置"启用 Mock 模式进行演示与联调。</div>
        </div>
        <div class="card__ft">
          <button class="btn btn--ghost" id="btn-download" type="button" disabled>下载标注图</button>
          <button class="btn" id="btn-run" type="button" disabled>开始推理</button>
        </div>
      </div>
    </div>

    <div class="spacer"></div>

    <div class="card">
      <div class="card__hd">
        <div class="card__title">检测结果</div>
        <span class="pill" id="pill-summary">—</span>
      </div>
      <div class="card__bd">
        <div style="overflow:auto;border:1px solid var(--border);border-radius:12px">
          <table class="table">
            <thead>
              <tr>
                <th>标签</th>
                <th>置信度</th>
                <th>框(x1,y1,x2,y2)</th>
              </tr>
            </thead>
            <tbody id="result-tbody">
              <tr><td colspan="3" class="muted">尚无结果</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

export function viewStream() {
  return `
    <div class="grid">
      <div class="card">
        <div class="card__hd">
          <div class="card__title">视频 / 实时推理输入</div>
          <span class="pill" id="stream-mode-pill">未就绪</span>
        </div>
        <div class="card__bd">
          <div class="segment" id="stream-source-switch">
            <button class="segment__item is-active" data-source="video" type="button">视频文件</button>
            <button class="segment__item" data-source="camera" type="button">摄像头实时</button>
          </div>

          <div class="spacer"></div>

          <div id="stream-video-panel">
            <div class="dropzone" id="video-dropzone">
              <div class="dropzone__title">拖拽视频到此处</div>
              <div class="dropzone__meta">支持 MP4 / MOV / AVI / MKV。你也可以点击按钮选择本地视频文件。</div>
              <input id="video-file-input" type="file" accept="video/*" style="display:none" />
              <div class="toolbar">
                <button class="btn btn--ghost" id="btn-pick-video" type="button">选择视频</button>
                <button class="btn btn--ghost" id="btn-toggle-video" type="button" disabled>暂停</button>
              </div>
            </div>
          </div>

          <div id="stream-camera-panel" style="display:none">
            <div class="toolbar">
              <button class="btn" id="btn-start-camera" type="button">启动摄像头</button>
              <button class="btn btn--ghost" id="btn-stop-camera" type="button" disabled>关闭摄像头</button>
            </div>
            <div class="help" style="margin-top:10px">
              摄像头访问通常要求页面运行在 <span class="mono">localhost</span> 或 HTTPS 环境下。
            </div>
          </div>

          <div class="spacer"></div>
          <div class="toolbar toolbar--wrap">
            <div class="toolbar__group">
              <span class="toolbar__label">局部缩放</span>
              <button class="btn btn--ghost btn--sm" id="stream-zoom-out" type="button">-</button>
              <button class="btn btn--ghost btn--sm" id="stream-zoom-reset" type="button">重置</button>
              <button class="btn btn--ghost btn--sm" id="stream-zoom-in" type="button">+</button>
              <span class="toolbar__value" id="stream-zoom-value">100%</span>
            </div>
          </div>
          <div class="preview preview--adaptive" id="stream-preview-shell">
            <video id="stream-video" class="media-source" playsinline muted></video>
            <canvas id="stream-canvas"></canvas>
          </div>
          <div class="help" style="margin-top:10px">
            提示：按住 <span class="mono">Ctrl/⌘</span> + 鼠标滚轮可在鼠标位置缩放；缩放后按住拖拽可平移查看局部区域。
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card__hd">
          <div class="card__title">推理控制</div>
          <span class="pill" id="stream-status-pill">等待输入源</span>
        </div>
        <div class="card__bd">
          <div class="segment" id="stream-task-switch">
            <button class="segment__item is-active" data-task="vehicle" type="button">🚗 车辆检测</button>
            <button class="segment__item" data-task="general" type="button">📦 通用检测</button>
          </div>
          <div class="spacer"></div>
          <form class="form" id="stream-form">
            <div class="row">
              <div class="field">
                <label>模型（按任务自动填充，可手动覆盖）</label>
                <input name="model" placeholder="例如：best.pt" />
              </div>
              <div class="field">
                <label>检测间隔（毫秒）</label>
                <input name="interval" type="number" min="150" step="50" value="800" />
              </div>
            </div>
            <div class="row">
              <div class="field">
                <label>置信度阈值 conf</label>
                <input name="conf" type="number" min="0" max="1" step="0.01" value="0.25" />
              </div>
              <div class="field">
                <label>IOU 阈值 iou</label>
                <input name="iou" type="number" min="0" max="1" step="0.01" value="0.45" />
              </div>
            </div>
            <div class="row" id="shot-mode-row">
              <div class="field">
                <label id="shot-mode-label">机位类型</label>
                <select name="shotMode">
                  <option value="fixed" selected>固定机位（机位位置不变）</option>
                  <option value="mobile">非固定（运动机位）</option>
                </select>
              </div>
              <div class="field">
                <label>说明</label>
                <div class="help" id="shot-mode-help">该选项会随请求传给后端，便于后续做稳像、补偿、运动建模与跟踪等策略扩展。</div>
              </div>
            </div>
            <div class="row">
              <div class="field">
                <label>显示</label>
                <select name="showLabels">
                  <option value="mapped" selected>优先中文映射</option>
                  <option value="raw">原始标签</option>
                </select>
              </div>
              <div class="field">
                <label>绘制模式</label>
                <select name="drawMode">
                  <option value="full">完整标注（框+标签）</option>
                  <option value="legend" selected>图例模式（框+侧栏图例）</option>
                  <option value="both">两者（框+标签+图例）</option>
                </select>
                <div class="help">图例模式：画面上只画检测框，类别/颜色/计数在下方图例面板展示。密集场景推荐。</div>
              </div>
            </div>
          </form>
          <div class="spacer"></div>
          <div class="help">
            视频/实时推理页面把"本地视频文件"和"摄像头实时流"放到同一个功能分组里，便于统一控制与后续扩展。
          </div>
        </div>
        <div class="card__ft">
          <button class="btn btn--ghost" id="btn-stop-stream-infer" type="button" disabled>停止推理</button>
          <button class="btn" id="btn-start-stream-infer" type="button" disabled>开始推理</button>
        </div>
      </div>
    </div>

    <div class="spacer"></div>

    <div class="card" id="stream-legend-card" style="display:none">
      <div class="card__hd">
        <div class="card__title">图例</div>
        <span class="pill" id="stream-legend-pill">—</span>
      </div>
      <div class="card__bd">
        <div id="stream-legend-body" style="display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start">
          <span class="muted">等待推理结果…</span>
        </div>
        <div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border)">
          <span style="font-weight:700" id="stream-legend-total">总计: 0</span>
        </div>
      </div>
    </div>

    <div class="card" id="stream-table-card">
      <div class="card__hd">
        <div class="card__title">当前帧检测结果</div>
        <span class="pill" id="stream-summary-pill">—</span>
      </div>
      <div class="card__bd">
        <div style="overflow:auto;border:1px solid var(--border);border-radius:12px">
          <table class="table">
            <thead>
              <tr>
                <th>标签</th>
                <th>置信度</th>
                <th>框(x1,y1,x2,y2)</th>
              </tr>
            </thead>
            <tbody id="stream-result-tbody">
              <tr><td colspan="3" class="muted">尚无结果</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function escapeAttr(s) {
  return escapeHtml(s).replace(/`/g, "&#96;");
}
