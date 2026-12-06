function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

function rand(min, max) {
  return min + Math.random() * (max - min);
}

const DEFAULT_LABELS = [
  "person",
  "car",
  "bus",
  "dog",
  "cat",
  "bicycle",
  "motorcycle",
];

/**
 * 生成 Mock 检测框（用于当前 web-backend 尚未落地时的演示/联调）。
 * 坐标为像素坐标：x1,y1,x2,y2。
 */
export async function mockDetectImage({ width, height }, params = {}) {
  const n = Math.floor(rand(2, 7));
  const detections = [];
  for (let i = 0; i < n; i++) {
    const w = rand(width * 0.12, width * 0.42);
    const h = rand(height * 0.12, height * 0.42);
    const x1 = rand(0, width - w);
    const y1 = rand(0, height - h);
    const x2 = x1 + w;
    const y2 = y1 + h;
    detections.push({
      label: DEFAULT_LABELS[Math.floor(rand(0, DEFAULT_LABELS.length))],
      score: clamp01(rand((params.conf ?? 0.25) + 0.05, 0.98)),
      box: [x1, y1, x2, y2],
    });
  }

  // 模拟耗时
  await new Promise((r) => setTimeout(r, 450 + Math.random() * 450));

  return {
    request_id: `mock_${Math.random().toString(16).slice(2)}`,
    engine: "mock",
    elapsed_ms: Math.round(350 + Math.random() * 500),
    image_width: width,
    image_height: height,
    detections,
  };
}
