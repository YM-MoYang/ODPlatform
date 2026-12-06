# frame_source — 统一帧输入源抽象

## 模块概述

`frame_source/` 是一个**自包含**的帧输入源抽象层，支持摄像头、视频文件、单张图片和图片文件夹的统一读取接口，并提供多线程和异步包装器。设计目标是可直接复制到任何 Python 项目中使用。

> **版本：** 2.0.0
> **作者：** 雨霓同学
> **依赖：** opencv-python, numpy, pydantic ≥ 2.0（不依赖 ODPlatform 其他模块）

**核心设计原则：**
- **自包含** — 不引用宿主项目的任何基础设施（common/constants/paths）
- **统一协议** — 所有输入源实现相同接口：`open()` → `read()` → `close()`
- **零拷贝** — `Frame.image` 直接传递 ndarray 引用，不复制
- **组合优于继承** — 包装器（Threaded/Async）通过组合包装任意 `FrameSource`

## 目录结构

```
frame_source/
├── __init__.py              # 公开 API 门面 + 三种工厂函数
├── factory.py               # 工厂函数（自动识源 + 包装）
│
├── core/                    # 核心抽象
│   ├── __init__.py
│   ├── base.py              # FrameSource 抽象基类
│   ├── config.py            # CameraConfig Pydantic 模型
│   └── types.py             # Frame / FrameInfo / SourceType 类型
│
├── sources/                 # 具体源实现
│   ├── __init__.py
│   ├── camera.py            # 摄像头源（跨平台）
│   ├── video.py             # 视频文件源（支持 seek）
│   ├── image.py             # 单图片 + 图片文件夹源
│   └── test/                # 集成测试脚本
│       ├── 01-YOLO基础测试.py
│       └── 06-线程采集+YOLO推理帧率测试.py
│
└── wrappers/                # 包装器
    ├── __init__.py
    ├── threaded.py          # 多线程采集包装器
    └── aio.py               # 异步接口包装器
```

---

## 核心类型

### FrameSource 抽象基类 (`core/base.py`)

```python
class FrameSource(ABC):
    def open(self) -> bool: ...              # 打开源
    def read(self) -> Frame | None: ...      # 读取一帧，耗尽返回 None
    def close(self) -> None: ...             # 释放资源
    def get_source_type(self) -> SourceType: ...
    def seek(self, frame=None, time_sec=None) -> bool: ...  # 可选跳转
    @property
    def seekable(self) -> bool: ...          # 默认 False

    # 内置：上下文管理器 + 迭代器协议
    def __enter__(self): ...
    def __exit__(self): ...      # return False（不吞异常）
    def __iter__(self): ...
    def __next__(self): ...      # 耗尽抛出 StopIteration
```

### Frame / FrameInfo (`core/types.py`)

```python
class SourceType(enum.Enum):
    CAMERA = "camera"
    VIDEO = "video"
    IMAGE = "image"
    IMAGE_FOLDER = "image_folder"

@dataclass(frozen=True)
class FrameInfo:
    width: int
    height: int
    source_type: SourceType
    source_path: str
    frame_index: int
    total_frames: int | None
    timestamp: float
    fps: float
    filename: str | None
    resolution: tuple[int, int]   # (width, height) 只读属性

@dataclass
class Frame:
    image: np.ndarray    # BGR 格式，零拷贝传递
    info: FrameInfo
    # 便捷属性：resolution, width, height
```

### CameraConfig (`core/config.py`)

```python
class CameraBackend(LiteralString):
    AUTO = "auto"
    MSMF = "msmf"     # Windows
    DSHOW = "dshow"   # Windows
    V4L2 = "v4l2"     # Linux

class CameraCodec(LiteralString):
    MJPG = "MJPG"
    YUYV = "YUYV"
    H264 = "H264"
    MP4V = "MP4V"

class CameraConfig(BaseModel):
    camera_id: int = 0       # ge=0
    width: int = 1280        # 1-7680
    height: int = 720        # 1-4320
    fps: int = 30            # 1-1000
    backend: CameraBackend = "auto"
    codec: CameraCodec = "MJPG"

    # extra='forbid', validate_assignment=True
```

---

## 具体源实现

### 1. CameraSource (`sources/camera.py`)

```python
source = CameraSource(CameraConfig(camera_id=0, width=1920, height=1080, fps=60))
source.open()
frame = source.read()
```

**关键踩坑记录（"撞墙" 文档）：**

| 问题 | 解决方案 |
|---|---|
| MSMF 后端帧率暴跌 20-30% | 必须在创建 `cv2.VideoCapture` 前设置 `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` |
| 参数设置顺序 | 先 width→height，再 FOURCC，最后 FPS（否则 MSMF 高帧率设置丢失） |
| 延迟初始化 | MSMF/DShow 需要一次 `read()` 才能触发驱动协商，之后 `get()` 才返回实际值 |
| 参数验证 | 协商后比较请求值 vs 实际值，偏差 >10% 警告 |

### 2. VideoSource (`sources/video.py`)

```python
source = VideoSource("video.mp4")
source.open()
source.seek(frame=100)       # 跳转到第 100 帧
source.seek(time_sec=5.0)    # 跳转到 5 秒处
print(source.duration)       # 视频总时长（秒）

# seekable = True
# seek 只能用 frame 或 time_sec 其一（XOR 验证）
```

### 3. ImageSource / ImageFolderSource (`sources/image.py`)

```python
# 单张图片
source = ImageSource("image.jpg")
source.open()
frame = source.read()  # 返回一次，之后返回 None
# frame.image 是 .copy() 副本

# 图片文件夹
source = ImageFolderSource("images/")
source.open()
source.seek(frame=10)  # 跳到第 10 张
frame = source.read()  # 按文件名排序迭代
# seekable = True
# 损坏的图片自动跳过（警告而非终止）
```

---

## 包装器

### ThreadedSource (`wrappers/threaded.py`)

解决"慢消费者拖累采集"问题。`inner.read()` 在后台 daemon 线程运行，主线程从 buffer 读取。

```python
source = ThreadedSource(
    inner=CameraSource(cfg),
    buffer="latest",       # 摄像头：最新帧优先（旧帧丢弃）
    buffer_size=1,         # maxsize=1
    warmup_frames=30,      # 丢弃前 30 帧（MSMF 稳定化）
    read_timeout=5.0,      # 读取超时
)

# 两种缓冲策略
# "latest"  - queue(maxsize=1)，最新帧覆盖旧帧 → 实时推理
# "bounded" - queue(maxsize=N)，旧帧丢弃 → 视频处理
```

**设计要点：**
- `_EOS` 哨兵对象标记源耗尽
- `close()` 先发信号 → 等 2s → 关 inner source
- `_capture_loop` 捕获全部异常，异常时推 `_EOS`（防止调用方永久挂起）
- 所有权转移：包装后不应直接操作 inner source

### AsyncSource (`wrappers/aio.py`)

为同步 `FrameSource` 添加 async/await 接口：

```python
source = AsyncSource(CameraSource(cfg))
async with source:
    async for frame in source:
        await process(frame)

# 不继承 FrameSource（async/sync 签名不兼容，继承会破坏 LSP）
# 内部使用 asyncio.to_thread() 将阻塞 I/O 卸载到线程池
```

**最佳实践：** 嵌套使用实现真正的异步并行采集

```python
async_source = AsyncSource(
    ThreadedSource(CameraSource(cfg))
)
# ThreadedSource → 后台线程并行采集
# AsyncSource → async 协议不阻塞事件循环
```

---

## 工厂函数 (`factory.py`)

推荐入口 — 传入字符串自动识源：

```python
# 自动识别并创建对应的 FrameSource
create_frame_source("0")           # 纯数字 → 摄像头
create_frame_source("video.mp4")   # 视频扩展名 → VideoSource
create_frame_source("image.jpg")   # 图片扩展名 → ImageSource
create_frame_source("images/")     # 目录 → ImageFolderSource

# 自动包装
create_threaded_source("0", camera_config)  # 自动识源 + ThreadedSource
create_async_source("video.mp4")             # 自动识源 + ThreadedSource + AsyncSource
```

---

## 使用示例

```python
from odp_platform.frame_source import (
    create_frame_source,
    create_threaded_source,
    create_async_source,
    CameraConfig,
)

# 同步：摄像头
with create_frame_source("0") as src:
    for frame in src:
        # frame.image: BGR ndarray
        # frame.info.fps: 实际帧率
        process(frame)

# 多线程：摄像头（低延迟）
config = CameraConfig(width=1920, height=1080, fps=60, codec="MJPG")
with create_threaded_source("0", config, warmup_frames=30) as src:
    for frame in src:
        process(frame)

# 异步：视频文件
async def main():
    async with create_async_source("video.mp4") as src:
        async for frame in src:
            await async_process(frame)

# 视频：跳转 + 读取
src = create_frame_source("video.mp4")
src.open()
src.seek(time_sec=30.0)  # 从 30 秒开始
frame = src.read()
src.close()
```
