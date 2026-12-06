import { mockDetectImage } from "./mock.js";

function withTimeout(promise, ms) {
  if (!ms || ms <= 0) return promise;
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), ms);
  return Promise.race([
    promise(ctrl.signal).finally(() => clearTimeout(t)),
    new Promise((_, rej) => {
      ctrl.signal.addEventListener("abort", () => rej(new Error("请求超时")));
    }),
  ]);
}

/**
 * 约定的 Web API（未来 apps/web-backend FastAPI 落地后对齐）：
 * POST {baseUrl}/api/v1/infer/image
 * multipart/form-data:
 *  - image: file
 *  - conf: number (0~1)
 *  - iou: number (0~1)
 *  - model: string (可选)
 *
 * Response(JSON):
 * {
 *   request_id: string,
 *   engine: "odp_platform" | string,
 *   elapsed_ms: number,
 *   image_width: number,
 *   image_height: number,
 *   detections: [{ label: string, score: number, box: [x1,y1,x2,y2] }]
 * }
 */
export async function detectImage(file, params = {}, settings = {}, imageMeta = null) {
  const { conf, iou, model, ...extra } = params ?? {};
  const useMock = settings.useMock ?? true;
  const baseUrl = (settings.baseUrl ?? "").trim();

  if (useMock || !baseUrl) {
    if (!imageMeta) throw new Error("Mock 模式需要图像尺寸信息");
    return mockDetectImage(imageMeta, { conf, iou, model, ...extra });
  }

  const url = baseUrl.replace(/\/+$/, "") + "/api/v1/infer/image";
  const form = new FormData();
  form.append("image", file, file.name);
  if (conf !== undefined && conf !== null) form.append("conf", String(conf));
  if (iou !== undefined && iou !== null) form.append("iou", String(iou));
  if (model) form.append("model", String(model));
  // 允许扩展字段：例如 cameraMode=fixed|mobile、sourceType=video|camera 等
  Object.entries(extra).forEach(([k, v]) => {
    if (v === undefined || v === null || v === "") return;
    form.append(k, String(v));
  });

  const timeoutMs = settings.timeoutMs ?? 20000;
  const res = await withTimeout(
    (signal) =>
      fetch(url, {
        method: "POST",
        body: form,
        signal,
      }),
    timeoutMs,
  );

  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(`接口错误：HTTP ${res.status}${txt ? ` - ${txt.slice(0, 180)}` : ""}`);
  }

  const json = await res.json();
  if (!json || !Array.isArray(json.detections)) throw new Error("响应格式不符合约定（缺少 detections）");
  return json;
}
