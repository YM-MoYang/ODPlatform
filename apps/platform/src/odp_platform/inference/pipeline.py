#!/usr/bin/env python
# @FileName  : pipeline.py
# @Project   : ODPlatform
# @Function  : 多线程推理流水线 — 采集/推理/渲染/显示 四级解耦, 主线程不碰 GUI
"""多线程推理流水线 (含接缝: OutputSink / InferHooks / CancelToken).

★ 速度的关键: 主线程【只做 predict + 非阻塞派发 + 读按键】, 从不调
  cv2.imshow / cv2.waitKey. 显示在【独立线程】里用 cv2.pollKey (非阻塞) 刷新.

四级流水线:
    reader 线程  读帧 (相机→只留最新; 视频/图片→有界阻塞)
      → 主线程   批量 predict + 派发 + 周期 fire_progress + 4 个 cancel 查询点
      → render 线程  美化绘制 → sink.write → fire_frame → 叠 HUD
      → display 线程 imshow + pollKey (仅 show=True 时)

接缝 (向后 100% 兼容, CLI 不传等价老式行为):
  - output_sink: 任意 OutputSink 实现, 默认 LocalFileSink (CLI) 或 NullSink (no-save)
  - hooks      : InferHooks dataclass, 默认全空回调零开销
  - cancel_token: CancelToken, 默认 None → 主循环查询零开销

loop FPS 测量纪律 (见 7.9.3):
  - 批级测量 + 均摊到帧, 不在批内 for 逐帧 update
  - 不然滑动窗口会被几微秒的污染样本灌满
"""
from __future__ import annotations

import logging
import time
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from odp_platform.frame_source import SourceType, create_frame_source

from .cancel import CancelToken
from .hooks import FrameEvent, InferHooks, ProgressEvent
from .overlay import Metrics, draw_controls_panel, draw_hud, draw_pause
from .sinks import NullSink, OutputSink

logger = logging.getLogger(__name__)

_SENTINEL = object()


def _put_latest(q: Queue, item) -> None:
    """满则丢最旧再放 (latest-wins, 低延迟)."""
    try:
        q.put_nowait(item)
    except Full:
        try:
            q.get_nowait()
        except Empty:
            pass
        try:
            q.put_nowait(item)
        except Full:
            pass


def _put_block(q: Queue, item) -> None:
    """满则阻塞 (不丢, 存盘完整)."""
    while True:
        try:
            q.put(item, timeout=1.0)
            return
        except Full:
            continue


class _Controller:
    """暂停控制 (线程共享)."""
    def __init__(self) -> None:
        self._paused = Event()
    def toggle(self) -> None:
        self._paused.clear() if self._paused.is_set() else self._paused.set()
    def is_paused(self) -> bool:
        return self._paused.is_set()


# ============================================================================
# 显示状态 (render ↔ display 线程共享)
# ============================================================================
class _DisplayState:
    """显示参数 — render 线程读(HUD), display 线程写(zoom/缩放键).

    Python GIL 保证单 float/int 读写原子, 多字段快照用 lock.
    """

    # 变焦常量 (对齐 04-OpenCV可控推理.py 的口径)
    ZOOM_STEP = 0.1
    ZOOM_MIN = 1.0
    ZOOM_MAX = 5.0
    # 显示窗口缩放常量
    DISPLAY_SCALE_STEP = 1.1
    DISPLAY_MIN = 320
    DISPLAY_MAX = 3840

    def __init__(self, camera_width: int = 1280, camera_height: int = 720) -> None:
        self.zoom_factor: float = 1.0
        self.display_width: int = camera_width
        self.display_height: int = camera_height
        self._lock = Lock()

    # -- thread-safe access (render thread reads for HUD) --

    def snapshot(self) -> tuple[float, int, int]:
        """线程安全快照: (zoom_factor, display_width, display_height)."""
        with self._lock:
            return (self.zoom_factor, self.display_width, self.display_height)

    # -- display thread writes --

    def set_zoom(self, factor: float) -> None:
        with self._lock:
            self.zoom_factor = factor

    def set_display_size(self, w: int, h: int) -> None:
        with self._lock:
            self.display_width = w
            self.display_height = h

    @property
    def aspect_ratio(self) -> float:
        return self.display_width / self.display_height if self.display_height else 16.0 / 9.0


# ============================================================================
# reader 线程
# ============================================================================
class _Reader(Thread):
    """读帧线程. 相机: 只留最新 (低延迟); 视频/图片: 有界阻塞 (全处理不丢)."""

    def __init__(
        self,
        source,
        camera_config,
        *,
        live: bool,
        capacity: int,
        capture_fps,
        frame_stride: int = 1,
        buffer_all: bool = False,
    ) -> None:
        super().__init__(daemon=True)
        self._source = source
        self._camera_config = camera_config
        self._live = live
        self._capture_fps = capture_fps
        self._frame_stride = max(1, int(frame_stride))
        self._buffer_all = buffer_all
        queue_capacity = capacity if (live and buffer_all) else (1 if live else capacity)
        self.q: Queue = Queue(maxsize=queue_capacity)
        self._stop_evt = Event()
        self.source_type = None
        self.error: Exception | None = None
        # 摄像头实际参数 (open 后由 run() 填入, 给 HUD + 显示缩放用)
        self.camera_width: int = 0
        self.camera_height: int = 0
        self.camera_fps: float = 0.0

    def run(self) -> None:
        try:
            with create_frame_source(self._source, camera_config=self._camera_config) as src:
                self.source_type = src.get_source_type()
                t_prev = time.perf_counter()
                _first_frame = True
                _seen_frames = 0
                apply_stride = (
                    self._frame_stride
                    if self.source_type in (SourceType.CAMERA, SourceType.VIDEO)
                    else 1
                )
                for frame in src:
                    if self._stop_evt.is_set():
                        break
                    # 从首帧捕获摄像头实际参数 (给 HUD + 显示缩放用)
                    if _first_frame:
                        _first_frame = False
                        self.camera_width = frame.info.width
                        self.camera_height = frame.info.height
                        self.camera_fps = frame.info.fps or 30.0
                    now = time.perf_counter()
                    self._capture_fps.update((now - t_prev) * 1000)
                    t_prev = now
                    _seen_frames += 1
                    if apply_stride > 1 and ((_seen_frames - 1) % apply_stride != 0):
                        continue
                    if self._live and not self._buffer_all:
                        _put_latest(self.q, frame)
                    else:
                        _put_block(self.q, frame)
        except Exception as e:
            self.error = e
        finally:
            _put_block(self.q, _SENTINEL)

    def get(self, timeout: float):
        try:
            return self.q.get(timeout=timeout)
        except Empty:
            return None

    def get_nowait(self):
        try:
            return self.q.get_nowait()
        except Empty:
            return None

    def stop(self) -> None:
        self._stop_evt.set()


# ============================================================================
# render 线程
# ============================================================================
class _Renderer(Thread):
    """渲染线程: 美化绘制 → sink.write → fire_frame → 叠 HUD → 丢给显示队列."""

    def __init__(
        self,
        processor,
        in_q: Queue,
        out_q: Queue,
        *,
        drop: bool,
        output_sink: OutputSink,
        show: bool,
        show_info: bool,
        recording: bool,
        metrics: Metrics,
        hooks: InferHooks,
        # ---- 增强 HUD 信息 ----
        camera_width: int = 0,
        camera_height: int = 0,
        camera_fps: float = 0.0,
        display_state: _DisplayState | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self._proc = processor
        self._in = in_q
        self._out = out_q
        self._drop = drop
        self._sink = output_sink
        self._show = show
        self._show_info = show_info
        self._recording = recording
        self._m = metrics
        self._hooks = hooks
        self._stop_evt = Event()
        self._frame_idx = 0
        self._cam_w = camera_width
        self._cam_h = camera_height
        self._cam_fps = camera_fps
        self._disp_state = display_state

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        _consecutive_fails = 0
        _MAX_CONSECUTIVE_FAILS = 10   # 连续失败 N 次 → 判定配置故障, 熔断退出
        while not self._stop_evt.is_set():
            try:
                item = self._in.get(timeout=0.1)
            except Empty:
                continue
            if item is _SENTINEL:
                _put_block(self._out, _SENTINEL)
                break
            # 兼容新旧队列格式: (frame, result, labels, n) 或 (frame, result, labels, n, dets, parking_state)
            frame = item[0]
            result = item[1]
            labels = item[2]
            n = item[3]
            dets = item[4] if len(item) > 4 else None
            parking_state = item[5] if len(item) > 5 else None
            t0 = time.perf_counter()
            try:
                annotated = self._proc.draw(frame.image, result, labels, n,
                                           detections=dets, parking_state=parking_state)
            except Exception as e:
                _consecutive_fails += 1
                # 日志限流: 前 3 次每帧告警, 之后每 N 次告警一次, 避免刷屏
                if _consecutive_fails <= 3 or _consecutive_fails % 50 == 0:
                    logger.warning(
                        f"渲染单帧失败 (连续 {_consecutive_fails} 次), 跳过: {e}"
                    )
                if _consecutive_fails >= _MAX_CONSECUTIVE_FAILS:
                    logger.error(
                        f"连续 {_consecutive_fails} 帧渲染全部失败 — "
                        f"DrawStyle 配置可能有误, 熔断退出渲染线程. "
                        f"最后一次错误: {e}"
                    )
                    _put_block(self._out, _SENTINEL)
                    break
                continue
            # 成功则重置
            _consecutive_fails = 0
            self._m.render.update((time.perf_counter() - t0) * 1000)

            # ★ 接缝 1: sink.write (NullSink no-op, LocalFileSink 写本地, QtSignalSink 发 Qt 信号)
            self._sink.write(frame, annotated)

            # ★ 接缝 2: fire_frame
            if self._hooks.on_frame is not None:
                self._hooks.fire_frame(FrameEvent(
                    frame_idx=self._frame_idx,
                    image=frame.image,
                    annotated=annotated,
                    n_detections=n,
                    detections=None,
                    parking_state=parking_state,
                ))
            self._frame_idx += 1

            if self._show:
                # 永远 copy 给 HUD (sink 可能持有 annotated 引用, 不能就地改)
                disp = annotated.copy()
                # 增强 HUD: 传摄像头/显示/变焦信息
                _zoom, _dw, _dh = (1.0, 0, 0)
                if self._disp_state is not None:
                    _zoom, _dw, _dh = self._disp_state.snapshot()
                draw_hud(disp, self._m, n_dets=n, recording=self._recording,
                         show_info=self._show_info,
                         frame_index=self._frame_idx,
                         camera_width=self._cam_w,
                         camera_height=self._cam_h,
                         camera_fps=self._cam_fps,
                         display_width=_dw,
                         display_height=_dh,
                         zoom_factor=_zoom,
                         parking_state=parking_state)
                _put_latest(self._out, disp) if self._drop else _put_block(self._out, disp)


# ============================================================================
# display 线程 (★ 唯一碰 cv2.imshow/pollKey 的地方)
# ============================================================================
class _Display(Thread):
    """显示线程: imshow + pollKey (非阻塞) + 变焦/缩放/操作面板.

    交互功能 (对齐 04-OpenCV可控推理.py):
      - 鼠标滚轮: 缩放画面 (1.0x ~ 5.0x)
      - Trackbar 滑动条: 拖动缩放
      - 键 [1]: 缩小显示窗口 (保持横纵比)
      - 键 [2]: 放大显示窗口
      - 键 [Q]/[Esc]: 退出
      - 键 [Space]: 暂停/恢复
    """

    # Trackbar 整数常量 (cv2 trackbar 只支持 int, 1 单位 = 0.1x 焦距)
    _ZOOM_TB_MIN = 10   # 1.0x
    _ZOOM_TB_MAX = 50   # 5.0x

    def __init__(
        self,
        out_q: Queue,
        window_name: str,
        controller: _Controller,
        display_state: _DisplayState,
        legend_position: str = "top-right",
    ) -> None:
        super().__init__(daemon=True)
        self._out = out_q
        self._win = window_name
        self._ctrl = controller
        self._ds = display_state
        self._legend_pos = legend_position
        self._stop_evt = Event()
        self._key_lock = Lock()
        self._key = -1
        self._last = None

    def stop(self) -> None:
        self._stop_evt.set()

    def get_key(self) -> int:
        with self._key_lock:
            k, self._key = self._key, -1
            return k

    def run(self) -> None:
        import cv2

        # ---- 窗口 + 控件初始化 (必须在 imshow 之前) ----
        cv2.namedWindow(self._win, cv2.WINDOW_AUTOSIZE)

        # Trackbar 回调
        def _on_trackbar(val: int) -> None:
            self._ds.set_zoom(val / 10.0)

        cv2.createTrackbar("Zoom", self._win, self._ZOOM_TB_MIN,
                           self._ZOOM_TB_MAX, _on_trackbar)
        cv2.setTrackbarPos("Zoom", self._win, int(self._ds.zoom_factor * 10))

        # 鼠标滚轮回调
        def _on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
            if event == cv2.EVENT_MOUSEWHEEL:
                z = self._ds.zoom_factor
                if flags > 0:  # 向上滚动 → 放大
                    z = min(_DisplayState.ZOOM_MAX, z + _DisplayState.ZOOM_STEP)
                else:          # 向下滚动 → 缩小
                    z = max(_DisplayState.ZOOM_MIN, z - _DisplayState.ZOOM_STEP)
                self._ds.set_zoom(z)
                cv2.setTrackbarPos("Zoom", self._win, int(z * 10))

        cv2.setMouseCallback(self._win, _on_mouse)

        # ---- 主循环 ----
        poll = cv2.pollKey if hasattr(cv2, "pollKey") else (lambda: cv2.waitKey(1))
        while not self._stop_evt.is_set():
            frame = None
            try:
                item = self._out.get(timeout=0.03)
                if item is _SENTINEL:
                    pass
                else:
                    frame = item
                    self._last = frame
            except Empty:
                if self._ctrl.is_paused() and self._last is not None:
                    frame = self._last.copy()
                    draw_pause(frame)
            if frame is not None:
                # -- 应用变焦 + 显示尺寸缩放 --
                display_frame = self._apply_zoom(frame)
                # -- 操作提示面板 (zoom 之后画, 避免被放大裁切) --
                draw_controls_panel(display_frame, legend_position=self._legend_pos)
                cv2.imshow(self._win, display_frame)
            key = poll() & 0xFF
            if key != 255:
                self._handle_display_key(key, cv2)
                with self._key_lock:
                    self._key = key
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    def _apply_zoom(self, frame):
        """应用变焦裁切 + 显示尺寸缩放, 返回最终显示帧."""
        import cv2

        z = self._ds.zoom_factor
        dw = self._ds.display_width
        dh = self._ds.display_height

        if z > 1.0:
            # 中心裁切 → 放大到显示尺寸 (模拟光学变焦)
            h, w = frame.shape[:2]
            crop_w = int(w / z)
            crop_h = int(h / z)
            x1 = (w - crop_w) // 2
            y1 = (h - crop_h) // 2
            cropped = frame[y1:y1 + crop_h, x1:x1 + crop_w]
            return cv2.resize(cropped, (dw, dh), interpolation=cv2.INTER_LINEAR)
        elif dw > 0 and dh > 0:
            return cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
        else:
            return frame

    def _handle_display_key(self, key: int, cv2) -> None:
        """处理显示专用按键 (1/2 窗口缩放), 不污染主线程键队列."""
        if key == ord("2"):  # 放大显示窗口
            dw = min(_DisplayState.DISPLAY_MAX,
                     int(self._ds.display_width * _DisplayState.DISPLAY_SCALE_STEP))
            dh = int(dw / self._ds.aspect_ratio)
            self._ds.set_display_size(dw, dh)
        elif key == ord("1"):  # 缩小显示窗口
            dw = max(_DisplayState.DISPLAY_MIN,
                     int(self._ds.display_width / _DisplayState.DISPLAY_SCALE_STEP))
            dh = int(dw / self._ds.aspect_ratio)
            self._ds.set_display_size(dw, dh)


# ============================================================================
# 主编排
# ============================================================================
class ThreadedPipeline:
    """多线程流水线. run() 阻塞跑完, 填充 stats, 返回是否被用户中断."""

    def __init__(
        self,
        *,
        processor,
        source,
        camera_config,
        output_dir,
        output_sink: OutputSink,
        batch_size,
        save,
        show,
        show_info,
        window_name,
        warmup_frames,
        vid_stride=1,
        stream_buffer=False,
        hooks: InferHooks | None = None,
        cancel_token: CancelToken | None = None,
    ) -> None:
        self.proc = processor
        self.source = str(source)
        self.camera_config = camera_config
        self.output_dir = output_dir
        self.sink = output_sink
        self.batch_size = max(1, batch_size)
        self.save = save
        self.show = show
        self.show_info = show_info
        self.window_name = window_name
        self.warmup_frames = warmup_frames
        self.vid_stride = max(1, int(vid_stride))
        self.stream_buffer = bool(stream_buffer)
        self.hooks = hooks if hooks is not None else InferHooks()
        self.cancel_token = cancel_token

    def _is_cancelled(self) -> bool:
        """统一查询入口 (cancel_token 为 None 时永远 False, 零开销)."""
        return self.cancel_token is not None and self.cancel_token.is_cancelled()

    def run(self, stats) -> bool:
        m = Metrics()
        s = self.source
        live = s.isdigit() or s.lower().startswith(("rtsp://", "rtmp://"))
        eff_batch = 1 if live else self.batch_size
        render_drop = not self.save

        reader = _Reader(
            s,
            self.camera_config,
            live=live,
            capacity=max(eff_batch * 2, 8),
            capture_fps=m.capture,
            frame_stride=self.vid_stride,
            buffer_all=self.stream_buffer,
        )
        in_q: Queue = Queue(maxsize=max(eff_batch * 2, 4))
        out_q: Queue = Queue(maxsize=2)
        controller = _Controller()

        renderer = None
        display = None
        interrupted = False
        warmed = 0
        last_batch_end_t = None
        start_time = time.perf_counter()
        sink_opened = False

        reader.start()

        try:
            while True:
                # 暂停: 不 predict, 只查取消 + 读键
                if controller.is_paused():
                    if self._is_cancelled():           # ★ 查询点 1
                        logger.info("收到取消信号 (暂停状态), 退出.")
                        interrupted = True
                        break
                    if self._handle_key(display, controller):
                        interrupted = True
                        break
                    time.sleep(0.02)
                    continue

                # ★ 查询点 2: 取批之前查
                if self._is_cancelled():
                    logger.info("收到取消信号, 退出主循环.")
                    interrupted = True
                    break

                # 取一批
                first = reader.get(timeout=2.0)
                if first is None:
                    if reader.error:
                        raise reader.error
                    continue
                if first is _SENTINEL:
                    break
                batch = [first]
                ended = False
                for _ in range(eff_batch - 1):
                    nxt = reader.get_nowait()
                    if nxt is None:
                        break
                    if nxt is _SENTINEL:
                        ended = True
                        break
                    batch.append(nxt)

                # warmup: 丢弃前 N 帧
                if warmed < self.warmup_frames:
                    warmed += len(batch)
                    if ended:
                        break
                    continue

                # 首批时拉起 renderer/display + 开 sink
                if renderer is None:
                    try:
                        self.sink.open(self.output_dir, reader.source_type)
                        sink_opened = True
                    except Exception as e:
                        logger.error(f"sink.open 失败, 退化用 NullSink: {e}")
                        self.sink = NullSink()
                        self.sink.open(self.output_dir, reader.source_type)
                        sink_opened = True

                    # ★ 创建显示状态 (用摄像头实际参数初始化显示尺寸)
                    cam_w = reader.camera_width or 1280
                    cam_h = reader.camera_height or 720
                    disp_state = _DisplayState(camera_width=cam_w, camera_height=cam_h)

                    renderer = _Renderer(
                        self.proc, in_q, out_q,
                        drop=render_drop,
                        output_sink=self.sink,
                        show=self.show,
                        show_info=self.show_info,
                        recording=self.save,
                        metrics=m,
                        hooks=self.hooks,
                        camera_width=cam_w,
                        camera_height=cam_h,
                        camera_fps=reader.camera_fps,
                        display_state=disp_state,
                    )
                    renderer.start()
                    if self.show:
                        display = _Display(out_q, self.window_name, controller, disp_state,
                                         legend_position=self.proc.legend_position)
                        display.start()

                # --- 主线程: 批量 predict ---
                # 首批推理时 GPU 需要 JIT 编译 CUDA kernel, 耗时 10-30 秒属正常
                _first_batch = (stats.frames == 0)
                if _first_batch:
                    logger.info(
                        "首次推理中 (GPU 预热 / CUDA kernel 编译, 约 10-30 秒, 请稍候)..."
                    )
                    # 心跳线程：每 3 秒打一个点, 证明没卡死
                    _heartbeat_stop = Event()
                    def _heartbeat():
                        _dots = 0
                        while not _heartbeat_stop.wait(3.0):
                            _dots += 1
                            logger.info(
                                "  仍在等待 GPU 预热... (%d秒, 首次编译较慢, 请耐心)" % (_dots * 3)
                            )
                    _heartbeat_thread = Thread(target=_heartbeat, daemon=True)
                    _heartbeat_thread.start()

                images = [f.image for f in batch]
                results, labels_list, n_list, batch_dt = self.proc.infer_batch(images)

                if _first_batch:
                    _heartbeat_stop.set()
                    logger.info("GPU 预热完成! 后续推理将恢复正常速度.")
                stats.infer_time_sec += batch_dt
                for frame, result, labels, n in zip(batch, results, labels_list, n_list):
                    stats.frames += 1
                    stats.detections += n
                    for name in labels:
                        stats.per_class[name] = stats.per_class.get(name, 0) + 1
                    m.add_speed(getattr(result, "speed", None))

                    # ★ parking: 提取 Detection → 更新车位占用状态
                    dets = self.proc.to_detections(result, labels) if hasattr(self.proc, "to_detections") else []
                    parking_state = self.proc.update_parking(dets, frame.image.shape, frame.info.frame_index) if hasattr(self.proc, "update_parking") else None
                    if parking_state is not None:
                        stats.parking_occupied = parking_state.occupied_count
                        stats.parking_free = parking_state.empty_count

                    # 不在这里 update m.loop, 批级测量在循环外做
                    if render_drop:
                        _put_latest(in_q, (frame, result, labels, n, dets, parking_state))
                    else:
                        _put_block(in_q, (frame, result, labels, n, dets, parking_state))

                    # ★ 周期 fire_progress
                    if (self.hooks.on_progress is not None
                            and stats.frames % self.hooks.progress_interval_frames == 0):
                        self.hooks.fire_progress(ProgressEvent(
                            frame_idx=stats.frames,
                            total_frames=None,
                            elapsed_sec=time.perf_counter() - start_time,
                            fps_loop=m.loop.fps,
                            fps_infer=m.infer.fps,
                            detections_total=stats.detections,
                            parking_state=parking_state,
                        ))

                # ★ 批级测量 loop FPS, 均摊到每帧填窗口
                batch_end_t = time.perf_counter()
                if last_batch_end_t is not None:
                    per_frame_loop_ms = (batch_end_t - last_batch_end_t) * 1000 / len(batch)
                    for _ in batch:
                        m.loop.update(per_frame_loop_ms)
                last_batch_end_t = batch_end_t

                # ★ 查询点 3: 派发完查
                if self._is_cancelled():
                    logger.info("收到取消信号 (派发后), 退出.")
                    interrupted = True
                    break

                # ★ 查询点 4: 读键
                if self._handle_key(display, controller):
                    interrupted = True
                    break
                if ended:
                    break
        finally:
            reader.stop()
            _put_block(in_q, _SENTINEL)
            if renderer is not None:
                renderer.join(timeout=3.0)
                renderer.stop()
            if display is not None:
                time.sleep(0.05)
                display.stop()
                display.join(timeout=1.0)
            if sink_opened:
                try:
                    self.sink.close()
                except Exception as e:
                    logger.warning(f"sink.close 异常 (已吞): {e}")

        _write_fps(stats, m)
        logger.info("流水线收尾: 捕获 %.1f | 推理 %.1f | 渲染 %.1f | loop %.1f FPS"
                    % (m.capture.fps, m.infer.fps, m.render.fps, m.loop.fps))
        return interrupted

    def _handle_key(self, display, controller) -> bool:
        """读显示线程抓到的键. 返回是否要退出."""
        if display is None:
            return False
        key = display.get_key()
        if key in (ord("q"), 27):
            logger.info("用户请求退出 (q/Esc).")
            return True
        if key == ord(" "):
            controller.toggle()
            logger.info("已暂停 (空格恢复)" if controller.is_paused() else "已恢复")
        return False


def _write_fps(stats, m: Metrics) -> None:
    snap = m.snapshot()
    stats.capture_fps = snap["capture_fps"]
    stats.infer_fps = snap["infer_fps"]
    stats.render_fps = snap["render_fps"]
    stats.loop_fps = snap["loop_fps"]
    stats.current_fps = snap["current_fps"]
    stats.speed_ms = snap["speed_ms"]
