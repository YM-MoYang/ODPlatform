# inference — 推理服务

## 模块概述

`inference/` 提供完整的 YOLO 推理流水线，支持图片、视频、摄像头、RTSP 流输入，具备多线程采集-推理-渲染-显示四段式架构、车位占用检测、业务钩子定制和可插拔输出适配。

**核心设计原则：**
- **三段式可扩展性** — OutputSink（输出）/ InferHooks（回调）/ CancelToken（取消）三个"接缝"供外部定制
- **多线程解耦** — 采集、推理、渲染、显示四个阶段独立线程
- **永不抛异常** — 所有异常打包进 `InferResult.error`
- **实时优先** — 摄像头源使用 latest-wins 队列（低延迟），视频源使用阻塞队列（不丢帧）

## 目录结构

```
inference/
├── __init__.py           # 公开 API 门面（20 个符号）
├── service.py            # 推理编排器（InferService.predict）
├── pipeline.py           # 多线程推理流水线（ThreadedPipeline）
├── pipeline_config.py    # 流水线配置加载（infer_pipeline.yaml）
├── sinks.py              # 输出适配器（OutputSink / LocalFileSink / NullSink）
├── cancel.py             # 可取消令牌（CancelToken）
├── hooks.py              # 生命周期回调（InferHooks / FrameEvent / ProgressEvent）
├── overlay.py            # 屏幕 HUD 叠加层 + 多维度 FPS 测量
└── parking.py            # 车位占用追踪（SlotTracker / MovingSlotTracker）
```

---

## 核心功能详解

### 1. InferService (`service.py`)

推理编排的主入口：

```python
service = InferService()
result = service.predict(
    yaml_path="infer.yaml",           # D5 推理配置
    pipeline_yaml="infer_pipeline.yaml",  # 流水线配置
    cli_args={"source": "0", ...},    # CLI 覆盖参数
    beautify=True,                    # 使用 BeautifyVisualizer
    threaded=True,                    # 使用多线程流水线
    warmup_frames=30,                 # 摄像头预热帧数
    window_name="ODPlatform Infer",   # 显示窗口标题
    show_info=True,                   # 显示 HUD 信息面板
    output_sink=None,                 # 可插拔输出（None=默认 LocalFileSink）
    hooks=None,                       # 业务回调（None=CLI 默认行为）
    cancel_token=None,                # 取消令牌（None=仅键盘退出）
    camera_motion="fixed",            # 摄像头运动模式
)
# → InferResult
```

**八阶段流水线：**

```
Phase 1: 配置加载
  ├── 加载 infer.yaml（D5） + infer_pipeline.yaml（流水线）
  └── DEFAULT < YAML < ENV < CLI（ConfigMerger）

Phase 2: 权重 + 模型
  ├── resolve_model_path
  └── ultralytics.YOLO(model)(懒导入)

Phase 3: 流水线配置
  ├── 构建 CameraConfig（来自 pipeline config）
  ├── 构建 BeautifyVisualizer（class names + label mapping + color mapping）
  └── 创建 OutputSink（按 source_type 选择）

Phase 4: 车位追踪器（条件创建）
  ├── parking.enabled=True 且 source 为视频/摄像头 → SlotTracker 或 MovingSlotTracker
  └── 图片源 → 不创建（无连续帧）

Phase 5: 帧处理器
  └── _FrameProcessor(infer_batch, to_detections, update_parking, draw)

Phase 6: 流水线运行
  ├── create_frame_source / create_threaded_source（根据 source）
  └── ThreadedPipeline.run(stats)

Phase 7: 输出关闭
  └── sink.close()

Phase 8: 审计快照
  ├── 系统信息 + 配置 + 流水线 + 统计
  └── 写入 odp_audit.json
```

### 2. InferResult 数据结构

```python
@dataclass(frozen=True)
class InferResult:
    success: bool
    output_dir: Path | None     # 输出目录
    stats: InferStats | None    # 推理统计
    infer_time: float           # 推理耗时（秒）
    saved: int                  # 保存的文件数
    error: str | None           # 错误信息
    audit_path: Path | None     # 审计文件路径
    log_path: Path | None       # 日志文件路径
```

### 3. InferStats 数据结构

```python
@dataclass
class InferStats:
    frames: int                 # 总帧数
    detections: int             # 总检测数
    per_class: dict[str, int]   # 逐类别检测计数
    infer_time_sec: float       # 推理总耗时
    avg_fps: float              # 平均 FPS（只读属性）
    avg_latency_ms: float       # 平均延迟（只读属性）
    # 多维度 FPS
    fps_capture: float          # 采集 FPS
    fps_infer: float            # 推理 FPS
    fps_render: float           # 渲染 FPS
    fps_loop: float             # 主循环 FPS
    # 车位统计
    parking_state: dict | None
```

---

### 3. ThreadedPipeline (`pipeline.py`)

四段式多线程流水线架构：

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Reader      │    │  Main        │    │  Renderer    │    │  Display     │
│  (daemon)    │───→│  (predict)   │───→│  (draw)      │───→│  (imshow)    │
│              │    │              │    │              │    │              │
│ 采集帧       │    │ YOLO 推理    │    │ 美化 + HUD   │    │ 显示 + 按键  │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
       ↑                                                          │
       │  latest-wins 队列（摄像头）                               │
       │  bounded 队列（视频/图片）                                │
       └──────────────────────────────────────────────────────────┘
```

**设计要点：**
- 四个独立 daemon 线程，main 线程不阻塞
- 摄像头源：`queue.Queue(maxsize=1)` + latest-wins 语义（旧帧直接丢弃）
- 视频/图片源：阻塞队列（不丢帧，完整处理）
- 四个取消检查点（每次 check `cancel_token.is_cancelled()`）
- 首帧 GPU 预热：心跳线程每 3s 输出进度
- 渲染线程断路器：连续 10 次失败 → 线程退出
- 显示线程唯一操作 `cv2.imshow`/`pollKey`
- 鼠标滚轮缩放 + 按键 `[1]`/`[2]` 切换窗口尺寸

---

### 4. 可扩展"接缝"

#### OutputSink (`sinks.py`)

```python
class OutputSink(ABC):
    def open(self, output_dir: Path, source_type: SourceType) -> None: ...
    def write(self, frame: np.ndarray, annotated: np.ndarray) -> None: ...
    def close(self) -> None: ...

# 内置实现
LocalFileSink()  # 视频 → output.mp4，图片 → .jpg 文件
NullSink()       # 空操作（基准测试 / --no-save 模式）
```

#### InferHooks (`hooks.py`)

```python
@dataclass
class InferHooks:
    on_frame: Callable[[FrameEvent], None] | None = None
    on_progress: Callable[[ProgressEvent], None] | None = None
    on_complete: Callable[[], None] | None = None
    on_error: Callable[[Exception], None] | None = None
    progress_interval_frames: int = 30  # 每 N 帧触发 on_progress
```

所有回调包裹在 try/except 中，业务异常绝不中断流水线。

#### CancelToken (`cancel.py`)

```python
token = CancelToken()
token.cancel()            # 发送取消信号（幂等）
token.is_cancelled()      # 非阻塞查询
token.wait(timeout=1.0)   # 阻塞等待取消

# 流水线在 4 个固定点查询 is_cancelled()，最大延迟 < 2s
```

---

### 5. FPS 测量 (`overlay.py`)

五维度 FPS 计数器：

| 维度 | 说明 |
|---|---|
| `fps_capture` | 采集线程帧率（受限于摄像头硬件） |
| `fps_infer` | GPU 推理帧率（受限于模型复杂度） |
| `fps_render` | 渲染线程帧率（受限于美化 + HUD 开销） |
| `fps_loop` | 主循环批处理帧率 |
| `fps_current` | 瞬时帧率（最近 30 帧滑动窗口） |

**HUD 信息面板：** 半透明叠加在左上角，显示 FPS、帧索引、检测数、GPU 型号、录制状态等。

---

### 6. 车位追踪 (`parking.py`)

支持两种模式：

#### 固定摄像头 (`SlotTracker`)

- 预定义 ROI 多边形槽位 或从首帧检测结果自动发现
- 使用 `cv2.pointPolygonTest` 检测中心点是否在 ROI 内
- IoU 作为后备匹配
- 贪心分配（每个检测到一个槽位，每个槽位到一个检测）
- 未匹配槽位保持上一帧状态（防闪烁）

#### 移动摄像头 (`MovingSlotTracker`)

- 无固定 ROI；每帧从检测结果动态提取槽位位置
- 帧间 IoU 贪心匹配追踪
- EMA 平滑（alpha=0.7）减少噪声漂移
- 因摄像头移动而出现/消失的槽位不计入状态变化
- 连续消失超过阈值帧数 → 从统计中排除

```python
@dataclass
class ParkingConfig:
    enabled: bool = False
    slots: list[ParkingSlotConfig] = None  # 预定义槽位
    occupied_classes: list[int] = None     # 占用类别 ID
    empty_classes: list[int] = None        # 空闲类别 ID
    match_iou: float = 0.3
    match_center_inside: bool = True
    camera_motion: str = "fixed"           # "fixed" / "moving"
    disappear_threshold_frames: int = 30
```

---

### 7. PipelineConfig (`pipeline_config.py`)

加载 `infer_pipeline.yaml`，管理非 D5 的配置：

```python
config = load_pipeline_config("infer_pipeline.yaml")
# → PipelineConfig(
#     camera_raw={...},         # CameraConfig 参数
#     viz_enabled=True,         # 启用美化
#     viz_mode="legend",        # 图例模式
#     legend_position="top-right",
#     use_label_mapping=True,
#     label_mapping={0: "car", 1: "person"},
#     color_mapping={"car": (0,255,0)},
#     font_path=None,
#     parking=ParkingConfig(...),
#   )
```

**设计要点：**
- YAML 用户层键名（`box_thickness`, `text_scale`）通过映射翻译为 `DrawStyle` 内部名（`line_width`, `font_size`）
- 颜色使用 `[B,G,R]` 列表格式 → 内部转换为元组
- 文件未找到时返回默认值 + 警告（不崩溃）
- 仅文件名 → 自动解析到 `RUNTIME_CONFIGS_DIR`

---

## 依赖关系

```
inference/
  ├── common.log_rename       # 日志重命名
  ├── common.model_path       # 模型查找
  ├── common.paths            # 目录路径
  ├── common.system_utils     # 环境采集
  ├── common.config_log       # 配置日志
  ├── runtime_config          # 配置合并
  ├── frame_source            # 帧源抽象
  ├── visualization           # 美化可视化
  ├── ultralytics.YOLO        # 推理引擎（懒导入）
  ├── cv2                     # OpenCV 显示/绘制
  └── numpy                   # 数组处理
```

## 使用示例

```python
from odp_platform.inference import (
    infer_yolo, InferService,
    LocalFileSink, NullSink,
    InferHooks, CancelToken,
)

# 方式 1：命令行等价
result = infer_yolo(
    source="0",
    model="best.pt",
    show=True,
    save=True,
)

# 方式 2：Web/桌面集成
def on_frame(event):
    # 发送帧到 WebSocket / GUI
    send_to_client(event.annotated, event.n_detections)

def on_progress(event):
    update_progress_bar(event.frame_idx, event.total_frames)

service = InferService()
result = service.predict(
    yaml_path="infer.yaml",
    pipeline_yaml="infer_pipeline.yaml",
    cli_args={"source": "video.mp4"},
    output_sink=RemoteSink("http://api/upload"),  # 自定义输出
    hooks=InferHooks(on_frame=on_frame, on_progress=on_progress),
    cancel_token=CancelToken(),  # 可由外部取消
)
```

## 设计模式总结

| 模式 | 应用位置 | 说明 |
|---|---|---|
| 策略模式 | OutputSink | 本地文件 / 空操作 / 远程 可互换 |
| 观察者模式 | InferHooks | 帧/进度/完成/错误 生命周期回调 |
| 模板方法 | ThreadedPipeline.run | 4 段固定结构 + 子类化钩子 |
| 生产者消费者 | pipeline.py 四线程 | reader → main → renderer → display |
| 断路器 | renderer 线程 | 连续 10 次失败 → 自动退出 |
| 接缝模式 | OutputSink / Hooks / CancelToken | 外部自定义不修改核心代码 |
