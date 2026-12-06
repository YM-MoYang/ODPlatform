/**
 * 标签布局引擎 — 移植自 visualization 模块的 PlacementEngine + LayoutCalculator.
 *
 * 核心能力:
 *   1. 按置信度降序排序 (高分优先放置)
 *   2. 智能标签定位: ABOVE → INSIDE_TOP → BELOW 三级回退
 *   3. 右越界自适应: 标签超出画面右边界时翻到框右侧
 *   4. 碰撞检测: 跳过与已放置标签重叠超过阈值的标签
 *   5. 固定色板: 按 class_id 分配颜色, 同类别同色
 */

// ── 20 色色板 (与 Python visualization 模块 _COLORS 对齐, 转 HSL) ──
const PALETTE = [
  { h: 120, s: 90, l: 50 },  // 绿
  { h: 210, s: 90, l: 50 },  // 蓝
  { h: 0,   s: 90, l: 50 },  // 红
  { h: 180, s: 90, l: 50 },  // 青
  { h: 51,  s: 90, l: 50 },  // 黄
  { h: 300, s: 90, l: 50 },  // 品红
  { h: 80,  s: 90, l: 50 },  // 黄绿
  { h: 200, s: 90, l: 50 },  // 天蓝
  { h: 30,  s: 90, l: 50 },  // 橙
  { h: 270, s: 90, l: 50 },  // 紫
  { h: 160, s: 60, l: 55 },  // 浅青
  { h: 290, s: 60, l: 55 },  // 浅品
  { h: 40,  s: 60, l: 55 },  // 浅黄
  { h: 170, s: 50, l: 35 },  // 深青
  { h: 280, s: 50, l: 35 },  // 深品
  { h: 45,  s: 50, l: 35 },  // 深黄
  { h: 120, s: 50, l: 25 },  // 深绿
  { h: 210, s: 50, l: 25 },  // 深蓝
  { h: 0,   s: 50, l: 25 },  // 深红
  { h: 0,   s: 0,  l: 60 },  // 浅灰
];

/**
 * 按 class_id 取固定颜色.
 * @param {number} index
 * @returns {{h:number, s:number, l:number}}
 */
export function getColor(index) {
  return PALETTE[Math.abs(index) % PALETTE.length];
}

/**
 * 按 label 字符串哈希取颜色 (无 class_id 时的回退).
 * @param {string} label
 * @returns {{h:number, s:number, l:number}}
 */
export function getColorByLabel(label) {
  let hash = 0;
  for (let i = 0; i < label.length; i++) {
    hash = ((hash << 5) - hash) + label.charCodeAt(i);
    hash |= 0;
  }
  return PALETTE[Math.abs(hash) % PALETTE.length];
}

// ── 默认样式 ──
export const DEFAULT_STYLE = {
  fontSize: 13,
  lineWidth: 2,
  paddingX: 7,
  paddingY: 4,
  radius: 6,
  collisionThresh: 0.15,  // 标签碰撞 IoU 阈值 (15%)
  maxLabels: 60,
};

/**
 * 计算单个标签的布局位置.
 *
 * 移植自 Python LayoutCalculator.compute().
 *
 * @param {{x1:number,y1:number,x2:number,y2:number}} detBox - 检测框 (canvas 坐标)
 * @param {{width:number,height:number}} textSize - 文本尺寸
 * @param {{width:number,height:number}} imgSize - 画布尺寸
 * @param {Object} style - 绘制样式
 * @returns {Object} LabelLayout
 */
export function computeLabelLayout(detBox, textSize, imgSize, style = {}) {
  const s = { ...DEFAULT_STYLE, ...style };
  const { x1, y1, x2, y2 } = detBox;
  const textW = textSize.width;
  const textH = textSize.height;
  const imgW = imgSize.width;
  const imgH = imgSize.height;

  const labelW = Math.max(textW + 2 * s.paddingX, 2 * s.radius);
  const labelH = textH + 2 * s.paddingY;
  const detW = x2 - x1;

  let labelX1 = x1 - Math.floor(s.lineWidth / 2);
  let position, labelY1, labelY2;

  // ── 三级回退: ABOVE → INSIDE_TOP → BELOW ──
  if (y1 - labelH >= 0) {
    position = "above";
    labelY1 = y1 - labelH;
    labelY2 = y1;
  } else if (y2 - y1 >= labelH + s.lineWidth * 2) {
    position = "inside_top";
    labelY1 = y1 - Math.floor(s.lineWidth / 2);
    labelY2 = y1 + labelH;
  } else {
    position = "below";
    labelY1 = y2 + s.lineWidth;
    labelY2 = Math.min(y2 + labelH + s.lineWidth, imgH);
    if (labelY2 > imgH) {
      labelY1 = imgH - labelH;
      labelY2 = imgH;
    }
  }

  let labelX2 = labelX1 + labelW;
  let alignRight = false;

  // ── 右越界: 翻到框右侧 ──
  if (labelX2 > imgW) {
    alignRight = true;
    labelX1 = x2 + Math.floor(s.lineWidth / 2) - labelW;
    labelX1 = Math.max(0, labelX1);
    labelX2 = labelX1 + labelW;
  }

  // ── 文本居中 ──
  const textX = labelX1 + Math.floor((labelW - textW) / 2);
  const textY = labelY1 + Math.floor((labelH - textH) / 2);

  return {
    box: { x1: labelX1, y1: labelY1, x2: labelX2, y2: labelY2 },
    textPos: { x: textX, y: textY },
    position,
    alignRight,
    labelWider: labelW > detW,
  };
}

/**
 * 碰撞检测: 标签矩形与已放置标签的 IoU 是否超过阈值.
 *
 * 移植自 Python PlacementEngine._has_overlap().
 *
 * @param {{x1:number,y1:number,x2:number,y2:number}} rect
 * @param {Array<{x1:number,y1:number,x2:number,y2:number}>} existing
 * @param {number} threshold - IoU 阈值 (默认 0.15)
 * @returns {boolean}
 */
export function hasOverlap(rect, existing, threshold = 0.15) {
  const ax1 = rect.x1, ay1 = rect.y1, ax2 = rect.x2, ay2 = rect.y2;
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  if (areaA <= 0) return false;

  for (const b of existing) {
    const bx1 = b.x1, by1 = b.y1, bx2 = b.x2, by2 = b.y2;
    const ix1 = Math.max(ax1, bx1);
    const iy1 = Math.max(ay1, by1);
    const ix2 = Math.min(ax2, bx2);
    const iy2 = Math.min(ay2, by2);
    const iw = Math.max(0, ix2 - ix1);
    const ih = Math.max(0, iy2 - iy1);
    if (iw * ih > areaA * threshold) return true;
  }
  return false;
}

/**
 * 计算所有检测结果的标签布局 (含碰撞检测).
 *
 * 移植自 Python PlacementEngine.compute().
 *
 * @param {Array} detections - 检测结果 [{label, score, box:[x1,y1,x2,y2], class_id?}, ...]
 * @param {CanvasRenderingContext2D} ctx - 用于文本测量
 * @param {{width:number,height:number}} canvasSize - 画布像素尺寸
 * @param {Object} style - 绘制样式
 * @returns {Array} placements
 */
export function computePlacements(detections, ctx, canvasSize, style = {}) {
  const s = { ...DEFAULT_STYLE, ...style };
  const drawn = [];
  const placements = [];

  // 按置信度降序 — 高分优先放置, 低分可能被碰撞跳过
  const sorted = [...detections].sort((a, b) => (b.score || 0) - (a.score || 0));

  ctx.font = `${s.fontSize}px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace`;

  for (const det of sorted) {
    if (placements.length >= s.maxLabels) break;

    const [bx1, by1, bx2, by2] = Array.isArray(det.box) ? det.box : [0, 0, 0, 0];

    // 标签文字
    const scoreStr = typeof det.score === "number" ? det.score.toFixed(2) : "0.00";
    const labelText = `${det.label} ${scoreStr}`;
    const metrics = ctx.measureText(labelText);
    const textSize = {
      width: metrics.width,
      height: s.fontSize,
    };

    const layout = computeLabelLayout(
      { x1: bx1, y1: by1, x2: bx2, y2: by2 },
      textSize,
      canvasSize,
      s,
    );

    const shouldDraw = !hasOverlap(layout.box, drawn, s.collisionThresh);

    // 颜色: class_id → 色板; 无 class_id → 基于 label 哈希
    let color;
    if (det.class_id !== undefined && det.class_id !== null && det.class_id >= 0) {
      color = getColor(det.class_id);
    } else {
      color = getColorByLabel(det.label || "unknown");
    }

    const placement = {
      detection: det,
      label: labelText,
      layout,
      boxRect: { x1: bx1, y1: by1, x2: bx2, y2: by2 },
      color,
      shouldDraw,
    };

    placements.push(placement);
    if (shouldDraw) {
      drawn.push(layout.box);
    }
  }

  return placements;
}
