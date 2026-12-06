# visualization — 检测结果美化引擎

## 模块概述

`visualization/` 是一个分层渲染引擎，提供检测框美化、中文标签支持、图例面板、碰撞检测等功能。采用模型无关的数据层设计，任何检测模型（YOLO、RT-DETR 等）只需转换为统一的 `Detection` 列表即可使用。

> **版本：** 2.0.0
> **作者：** 雨霓同学

**核心设计原则：**
- **模型无关** — `Detection` 是统一的中间表示，解耦模型输出与可视化代码
- **分层架构** — 数据类型 → 布局计算 → 文本缓存 → 渲染器 → 门面
- **国际化优先** — 内置 100+ 中英文类别名映射，Pillow 渲染器原生支持中文
- **多模式渲染** — full（框+标签）/ legend（框+图例）/ both（全部）
- **自适应缩放** — 所有尺寸参数可按图片分辨率自适应调整（以 720p 为基准）

## 目录结构

```
visualization/
├── __init__.py          # 公开 API 门面
├── visualizer.py        # 主门面：BeautifyVisualizer + Visualizer（兼容层）
│
└── core/                # 核心实现
    ├── __init__.py
    ├── data_types.py    # Detection / DrawStyle / FrameInput / LabelPosition / LegendEntry
    ├── labels.py        # 中英文类别名映射
    ├── draw_utils.py    # 圆角矩形 / 布局计算 / 碰撞检测
    ├── text_cache.py    # 文本尺寸缓存 + 跨平台字体查找
    └── renderers.py     # PillowTextRenderer（中文）/ OpenCVRenderer（回退）
```

---

## 核心类型

### Detection — 统一检测结果 (`core/data_types.py`)

```python
@dataclass
class Detection:
    x1: float; y1: float          # 左上角
    x2: float; y2: float          # 右下角
    class_name: str               # 类别名称
    confidence: float             # 置信度 [0, 1]
    class_id: int                 # 类别 ID
    extra: dict | None = None     # 扩展字段

    # 只读属性
    width: float
    height: float
    area: float
    box: tuple[int, int, int, int]  # 整数坐标

# 从 ultralytics Results 转换
def from_ultralytics(results, class_names) -> list[Detection]:
    # 按置信度降序排序
```

### DrawStyle — 绘制样式 (`core/data_types.py`)

```python
class DrawStyle(BaseModel):
    font_path: str | None = None
    font_size: int = 26            # 1-500
    line_width: int = 2            # 1-50
    padding_x: int = 8             # 0-500
    padding_y: int = 6             # 0-500
    radius: int = 4                # 0-500
    text_color: tuple[int,int,int] = (255,255,255)
    label_bg_alpha: int = 200       # 0-255
    box_fill_alpha: float = 0.12   # 0.0-1.0
    label_position: LabelPosition = LabelPosition.ABOVE

    @classmethod
    def from_image_size(height, width, **overrides) -> DrawStyle:
        # 以 720p 为基准等比缩放所有尺寸参数
        # 支持小数值作为比例因子（如 font_size=0.6 = 60% of adaptive）
```

**字段映射：** YAML 配置使用用户友好的键名（`box_thickness`, `text_scale`），内部自动映射为 `DrawStyle` 字段名（`line_width`, `font_size`）。

---

## 核心功能详解

### 1. 类别名映射 (`core/labels.py`)

内置 100+ 中英文翻译，覆盖停车场检测（PKLot）、植物病害和常见 COCO 类别：

```python
translate("car")         # → "汽车"
translate("person")      # → "行人"
translate("unknown_cls") # → "unknown_cls"（无映射时原样返回）

# 运行时注册
register("my_class", "自定义类别")
register_batch({"car": "轿车", "bus": "公交车"})

# 从数据集 YAML 加载
load_from_dataset_yaml("configs/datasets/PKLot.yaml")
# → {0: "汽车", 1: "空位"}（不修改全局映射表）

# 从配置目录批量扫描
load_from_configs_dir("configs/datasets/")
# → {"car": "汽车", "bus": "公交车", ...}（翻译后的全量映射）
```

**自定义优先级：** 自定义 > 内置 > 原样返回

---

### 2. 文本尺寸缓存 (`core/text_cache.py`)

在初始化时预计算所有 (类别名, 字号) 组合的文本边界框，运行时 O(1) 查询：

```python
cache = TextSizeCache(
    labels=["car", "person", "bus"],
    label_mapping={"car": "汽车"},
    font_path=None,     # 自动查找
    font_sizes=range(10, 42, 2),
)
width, height = cache.get_size("汽车", 26)
```

**字体查找策略（跨平台）：**
1. 精确文件路径 → 2. 模块内置 `fonts/` 目录 → 3. 系统字体目录（Windows/macOS/Linux）
4. 回退到 PIL 默认位图字体（不支持中文，警告提示）

**自适应字号：** 未预计算的字号使用最近邻等比缩放（不阻塞重测）

---

### 3. 布局计算 (`core/draw_utils.py`)

#### 圆角矩形 (`RoundedRect`)

纯 OpenCV 实现，不依赖 Pillow：

```python
RoundedRect.filled(img, pt1, pt2, color, radius)    # 圆角填充
RoundedRect.bordered(img, pt1, pt2, color, thickness, radius)  # 圆角边框
```

**自适应圆角：** 与检测框接触的角自动变直角（无缝视觉连接）

#### 三点位置优先级 (`LayoutCalculator`)

```
1. ABOVE    — 检测框上方（优先）
2. INSIDE_TOP — 框内上方（空间不足时）
3. BELOW    — 检测框下方（最后）
```

**右边界溢出处理：** 标签超出图片右边界时自动翻转到检测框右侧。

#### 碰撞检测 (`PlacementEngine`)

- 按置信度降序排列 → 逐个计算布局
- 与已放置标签面积重叠 > `collision_thresh`(默认 0.2) → 跳过该标签
- `max_labels` 限制最大标签数（默认 50）

---

### 4. 渲染器 (`core/renderers.py`)

#### PillowTextRenderer（默认，主力）

- 支持中文文本（通过 Pillow TrueType 字体）
- 关键性能优化：**不做 BGR↔RGB 颜色通道转换**
  - 直接 `Image.fromarray(ndarray)` 共享内存
  - 颜色通道 BGR 当 RGB 传给 Pillow（有意的"名义映射"）
  - 批量渲染：一张 Pillow 画布上绘制全部文本
- 框和标签背景使用 `RoundedRect`（纯 OpenCV）

#### OpenCVRenderer（回退）

- 使用 `cv2.rectangle` + `cv2.putText`（无中文支持）
- 在 Pillow 不可用的环境下作为保底方案

---

### 5. BeautifyVisualizer (`visualizer.py`)

主门面，组合所有核心组件：

```python
viz = BeautifyVisualizer(
    labels=["car", "person", "bus"],
    label_mapping={"car": "汽车"},     # 未指定的自动用 translate()
    color_mapping={"car": (0,255,0)},  # BGR 格式
    default_color=(0,255,0),           # 无映射类别使用
    font_path=None,                    # 自动查找
)

# 三种渲染模式
viz.draw(image, detections, style, mode="full")
# full   — 圆角框 + 标签背景 + 文本（默认）
# legend — 仅圆角框 + 侧边图例面板（密集场景）
# both   — 以上两者

# 便捷方法
viz.draw_from_ultralytics(image, ultralytics_results, class_names)

# 统计信息（上帧）
print(viz.last_stats)   # {"car": 5, "person": 3}
print(viz.last_total)   # 8
```

**图例面板绘制：**
- 半透明深色面板（78% 透明度）
- 四个角落可选（`top-right` 默认）
- 内容：标题"图例" → 逐类别色块 + 名称 + 计数 → 分隔线 → 总计数行
- 字号自适应（720p → 18px, 1080p → 27px）

### 6. Visualizer（兼容层）

继承 `BeautifyVisualizer`，增加碰撞检测引擎：

```python
viz = Visualizer(labels, ...)
viz.draw(image, detections, style, mode="full")
# 自动应用碰撞检测（旧 API 行为保留）
```

---

## 设计模式总结

| 模式 | 应用 | 说明 |
|---|---|---|
| 门面模式 | `BeautifyVisualizer` | 组合所有 core 组件，提供单一 `draw()` 入口 |
| 适配器模式 | `from_ultralytics()` | 将 YOLO 结果适配为统一的 `Detection` 列表 |
| 缓存模式 | `TextSizeCache` | 预计算尺寸 → O(1) 运行时查询 |
| 策略模式 | `LabelPosition` | ABOVE / INSIDE_TOP / BELOW 三点优先级 |
| 建造者模式 | `DrawStyle.from_image_size()` | 按图片尺寸自适应计算样式参数 |
| 模板方法 | `Renderer` 抽象基类 | `PillowTextRenderer` / `OpenCVRenderer` 可互换 |

---

## 使用示例

```python
from odp_platform.visualization import (
    BeautifyVisualizer, DrawStyle,
    from_ultralytics, translate,
)
import cv2

# 创建可视化器
viz = BeautifyVisualizer(
    labels=["car", "person", "bus"],
    label_mapping={"car": translate("car")},  # "汽车"
)

# 推理
from ultralytics import YOLO
model = YOLO("best.pt")
results = model("image.jpg")

# 转换为统一格式
image = cv2.imread("image.jpg")
detections = from_ultralytics(results[0], model.names)

# 按图片尺寸自适应样式
style = DrawStyle.from_image_size(image.shape[0], image.shape[1])

# 绘制（三种模式）
annotated = viz.draw(image, detections, style, mode="both")

# mode="full"    — 框 + 标签
# mode="legend"  — 框 + 图例面板
# mode="both"    — 全部
cv2.imwrite("output.jpg", annotated)

# 查看统计
print(viz.last_stats)  # {"汽车": 3, "行人": 1, "公交车": 2}
```
