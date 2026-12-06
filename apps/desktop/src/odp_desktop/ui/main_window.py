from __future__ import annotations

import json
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from odp_desktop.services.detector import DetectResult, build_detector
from odp_desktop.services.history import HistoryItem, clear_history, load_history, push_history
from odp_desktop.services.settings import AppSettings, load_settings, save_settings
from odp_desktop.services.stream_worker import StreamConfig, StreamWorker
from odp_desktop.ui.style import APP_QSS
from odp_desktop.widgets.zoom_view import ZoomView


def bgr_to_qimage(frame_bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def now_ms() -> int:
    return int(time.time() * 1000)


# 20 色色板 (HSL, H=[0,360) S=[0,255] L=[0,255])，与 Web 前端 layout.js PALETTE 对齐
_LEGEND_PALETTE_HSL = [
    (120, 229, 127), (210, 229, 127), (0, 229, 127), (180, 229, 127),
    (51, 229, 127), (300, 229, 127), (80, 229, 127), (200, 229, 127),
    (30, 229, 127), (270, 229, 127), (160, 153, 140), (290, 153, 140),
    (40, 153, 140), (170, 127, 89), (280, 127, 89), (45, 127, 89),
    (120, 127, 63), (210, 127, 63), (0, 127, 63), (0, 0, 153),
]


def _legend_color(index: int) -> "QColor":
    """按索引取固定颜色，同类别始终同色。"""
    from PySide6.QtGui import QColor
    h, s, l = _LEGEND_PALETTE_HSL[index % len(_LEGEND_PALETTE_HSL)]
    return QColor.fromHsl(h, s, l)


def _build_legend_widget(stats: dict[str, int],  # display_name → count
                         det_class_ids: dict[str, int],  # display_name → class_id
                         ) -> QWidget:
    """构建图例面板控件 — 色块 + 中文类别名 + 计数 + 总计。"""
    from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

    container = QFrame()
    container.setProperty("legend", True)
    v = QVBoxLayout(container)
    v.setContentsMargins(0, 8, 0, 4)
    v.setSpacing(8)

    # 各类别条目（按计数降序）
    flow = QHBoxLayout()
    flow.setSpacing(10)
    sorted_items = sorted(stats.items(), key=lambda kv: -kv[1])
    for display_name, count in sorted_items:
        cid = det_class_ids.get(display_name, 0)
        color = _legend_color(cid)

        chip = QFrame()
        chip.setProperty("legendChip", True)
        chip_layout = QHBoxLayout(chip)
        chip_layout.setContentsMargins(0, 0, 0, 0)
        chip_layout.setSpacing(6)

        # 色块
        swatch = QLabel()
        swatch.setFixedSize(14, 14)
        swatch.setStyleSheet(
            f"background: rgba({color.red()},{color.green()},{color.blue()},0.85); "
            f"border-radius: 3px; border: none;"
        )
        chip_layout.addWidget(swatch)

        # 类别名
        name_lbl = QLabel(display_name)
        name_lbl.setStyleSheet("font-weight: 600; font-size: 12px; border: none;")
        chip_layout.addWidget(name_lbl)

        # 计数
        count_lbl = QLabel(str(count))
        count_lbl.setStyleSheet("color: rgba(233,241,255,0.55); font-size: 11px; border: none;")
        chip_layout.addWidget(count_lbl)

        flow.addWidget(chip)
    flow.addStretch(1)
    v.addLayout(flow)

    # 总计行
    total = sum(stats.values())
    total_lbl = QLabel(f"总计: {total}")
    total_lbl.setStyleSheet("font-weight: 700; font-size: 12px;")
    v.addWidget(total_lbl)

    return container


# ── 任务配置：车辆检测 / 通用检测 ──
_TASK_PROFILES = [
    {
        "id": "vehicle",
        "name": "车辆检测",
        "model": "yolo26l.pt",
        "conf": 0.05,
        "iou": 0.45,
        "labels": {
            "car": "汽车", "bus": "公交车", "truck": "卡车",
            "motorcycle": "摩托车", "bicycle": "自行车", "tricycle": "三轮车",
            "license_plate": "车牌", "person": "行人",
            "traffic_light": "红绿灯", "traffic_sign": "交通标志",
        },
    },
    {
        "id": "general",
        "name": "通用检测",
        "model": "yolo26l.pt",
        "conf": 0.25,
        "iou": 0.45,
        "labels": {
            "person": "人员", "bicycle": "自行车", "car": "汽车",
            "motorcycle": "摩托车", "airplane": "飞机", "bus": "公交车",
            "train": "火车", "truck": "卡车", "boat": "船",
            "traffic_light": "红绿灯", "cat": "猫", "dog": "狗",
            "horse": "马", "sheep": "羊", "cow": "牛", "bird": "鸟",
            "elephant": "大象", "bear": "熊", "zebra": "斑马",
            "giraffe": "长颈鹿", "backpack": "背包", "umbrella": "雨伞",
            "handbag": "手提包", "suitcase": "行李箱", "sports_ball": "球",
            "skateboard": "滑板", "surfboard": "冲浪板", "tennis_racket": "网球拍",
            "bottle": "瓶子", "wine_glass": "酒杯", "cup": "杯子",
            "fork": "叉子", "knife": "刀", "spoon": "勺子", "bowl": "碗",
            "banana": "香蕉", "apple": "苹果", "sandwich": "三明治",
            "orange": "橙子", "broccoli": "西兰花", "carrot": "胡萝卜",
            "hot_dog": "热狗", "pizza": "披萨", "donut": "甜甜圈", "cake": "蛋糕",
            "chair": "椅子", "couch": "沙发", "potted_plant": "盆栽",
            "bed": "床", "dining_table": "餐桌", "toilet": "马桶",
            "tv": "电视", "laptop": "笔记本", "mouse": "鼠标",
            "remote": "遥控器", "keyboard": "键盘", "cell_phone": "手机",
            "microwave": "微波炉", "oven": "烤箱", "refrigerator": "冰箱",
            "book": "书", "clock": "时钟", "scissors": "剪刀",
        },
    },
]
_DEFAULT_TASK = "vehicle"


def _get_task_profile(task_id: str) -> dict:
    """按 id 查找任务配置，找不到返回第一个。"""
    for p in _TASK_PROFILES:
        if p["id"] == task_id:
            return p
    return _TASK_PROFILES[0]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ODPlatform Desktop")
        self.resize(1280, 760)
        self.setStyleSheet(APP_QSS)

        self.cfg: AppSettings = load_settings()
        self.detector = build_detector(base_url=self.cfg.base_url, use_mock=self.cfg.use_mock, timeout_ms=self.cfg.timeout_ms)
        self._task_id: str = _DEFAULT_TASK

        self._stream_worker: StreamWorker | None = None
        self._stream_last_result: DetectResult | None = None
        self._stream_last_frame: np.ndarray | None = None
        self._video_paused: bool = False
        # 解决"推理过程中缩放被重置"的关键状态：
        # 不要在每帧渲染时调用 fitInView/clear（会重置变换矩阵），而是：
        # - 仅在首次收到帧时 fit 一次
        # - 每帧只更新 pixmap，不重置 view transform
        self._stream_pixmap_item = None
        self._stream_overlay_items: list = []
        self._stream_need_fit: bool = True

        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.sidebar = self._build_sidebar()
        layout.addWidget(self.sidebar)

        self.main = QWidget()
        layout.addWidget(self.main, 1)
        main_layout = QVBoxLayout(self.main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.topbar = self._build_topbar()
        main_layout.addWidget(self.topbar)

        self.stack = QStackedWidget()
        main_layout.addWidget(self.stack, 1)

        self.page_dashboard = self._build_page_dashboard()
        self.page_image = self._build_page_image()
        self.page_stream = self._build_page_stream()
        self.page_history = self._build_page_history()
        self.page_settings = self._build_page_settings()
        self.page_about = self._build_page_about()

        for p in [
            self.page_dashboard,
            self.page_image,
            self.page_stream,
            self.page_history,
            self.page_settings,
            self.page_about,
        ]:
            self.stack.addWidget(p)

        self._select_nav("dashboard")
        self._refresh_dashboard()
        self._refresh_history_table()

        # File -> Exit
        exit_action = QAction("退出", self)
        exit_action.triggered.connect(self.close)
        self.menuBar().addAction(exit_action)

    # -----------------------------
    # Layout building
    # -----------------------------
    def _build_sidebar(self) -> QWidget:
        w = QFrame()
        w.setObjectName("Sidebar")
        w.setFixedWidth(280)
        v = QVBoxLayout(w)
        v.setContentsMargins(18, 18, 18, 18)
        v.setSpacing(10)

        # Brand
        brand = QFrame()
        brand_l = QVBoxLayout(brand)
        brand_l.setContentsMargins(10, 10, 10, 14)
        name = QLabel("ODPlatform")
        name.setObjectName("BrandName")
        desc = QLabel("Desktop Console")
        desc.setObjectName("BrandDesc")
        brand_l.addWidget(name)
        brand_l.addWidget(desc)
        v.addWidget(brand)

        self.nav_buttons: dict[str, QToolButton] = {}
        nav = QVBoxLayout()
        nav.setSpacing(6)
        v.addLayout(nav, 1)

        def add_nav(key: str, text: str):
            btn = QToolButton()
            btn.setProperty("nav", "true")
            btn.setText(text)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            btn.clicked.connect(lambda: self._select_nav(key))
            nav.addWidget(btn)
            self.nav_buttons[key] = btn

        add_nav("dashboard", "概览")
        add_nav("image", "图像检测")
        add_nav("stream", "视频/实时推理")
        add_nav("history", "历史记录")
        add_nav("settings", "设置")
        add_nav("about", "关于")

        # Footer
        footer = QFrame()
        f = QGridLayout(footer)
        f.setContentsMargins(6, 10, 6, 6)
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(6)

        f.addWidget(self._muted("连接"), 0, 0)
        self.lbl_conn = QLabel("Mock" if (self.cfg.use_mock or not self.cfg.base_url) else self.cfg.base_url)
        f.addWidget(self.lbl_conn, 0, 1)

        f.addWidget(self._muted("版本"), 1, 0)
        f.addWidget(QLabel("Alpha"), 1, 1)

        v.addWidget(footer)
        return w

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("Topbar")
        bar.setFixedHeight(64)
        l = QHBoxLayout(bar)
        l.setContentsMargins(18, 12, 18, 12)
        l.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(2)
        self.lbl_title = QLabel("ODPlatform")
        self.lbl_title.setObjectName("PageTitle")
        self.lbl_subtitle = QLabel("目标检测平台 Desktop 前端")
        self.lbl_subtitle.setObjectName("PageSubtitle")
        left.addWidget(self.lbl_title)
        left.addWidget(self.lbl_subtitle)
        l.addLayout(left, 1)

        btn_settings = QPushButton("连接设置")
        btn_settings.setProperty("ghost", True)
        btn_settings.clicked.connect(lambda: self._select_nav("settings"))
        l.addWidget(btn_settings)

        btn_quick = QPushButton("快速开始")
        btn_quick.clicked.connect(lambda: self._select_nav("image"))
        l.addWidget(btn_quick)

        btn_close = QPushButton("关闭")
        btn_close.setProperty("ghost", True)
        btn_close.clicked.connect(self.close)
        l.addWidget(btn_close)

        return bar

    def _muted(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setProperty("muted", True)
        return lbl

    def _card(self, title: str) -> tuple[QFrame, QVBoxLayout, QLabel]:
        card = QFrame()
        card.setProperty("card", True)
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(10)
        t = QLabel(title)
        t.setProperty("cardTitle", True)
        v.addWidget(t)
        return card, v, t

    # -----------------------------
    # Navigation
    # -----------------------------
    def _select_nav(self, key: str) -> None:
        for k, b in self.nav_buttons.items():
            b.setProperty("active", "true" if k == key else "false")
            b.style().unpolish(b)
            b.style().polish(b)

        if key == "dashboard":
            self.stack.setCurrentWidget(self.page_dashboard)
            self._set_page("概览", "平台状态与连接概览")
            self._refresh_dashboard()
        elif key == "image":
            self.stack.setCurrentWidget(self.page_image)
            self._set_page("图像检测", "单张图片推理（Mock 或后端 API）")
        elif key == "stream":
            self.stack.setCurrentWidget(self.page_stream)
            self._set_page("视频/实时推理", "视频文件与摄像头实时推理（抽帧）")
        elif key == "history":
            self.stack.setCurrentWidget(self.page_history)
            self._set_page("历史记录", "本地保存最近任务")
            self._refresh_history_table()
        elif key == "settings":
            self.stack.setCurrentWidget(self.page_settings)
            self._set_page("设置", "连接后端、超时与标签映射")
            self._load_settings_to_form()
        elif key == "about":
            self.stack.setCurrentWidget(self.page_about)
            self._set_page("关于", "已实现能力与后续建议")

    def _set_page(self, title: str, subtitle: str) -> None:
        self.lbl_title.setText(title)
        self.lbl_subtitle.setText(subtitle)

    # -----------------------------
    # Dashboard
    # -----------------------------
    def _build_page_dashboard(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(18, 18, 18, 18)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(14)

        c1, v1, _ = self._card("系统概览")
        self.lbl_dash_conn = QLabel("-")
        self.lbl_dash_last = QLabel("-")
        v1.addWidget(self._muted("连接模式"))
        v1.addWidget(self.lbl_dash_conn)
        v1.addSpacing(6)
        v1.addWidget(self._muted("最近一次任务"))
        v1.addWidget(self.lbl_dash_last)
        g.addWidget(c1, 0, 0)

        c2, v2, _ = self._card("接口约定（建议）")
        hint = QLabel("POST /api/v1/infer/image\nmultipart: image, conf, iou, model\nresp: {request_id, elapsed_ms, image_width, image_height, detections[]}")
        hint.setProperty("muted", True)
        hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v2.addWidget(hint)
        g.addWidget(c2, 0, 1)

        g.setColumnStretch(0, 3)
        g.setColumnStretch(1, 2)
        return w

    def _refresh_dashboard(self) -> None:
        conn = "Mock" if (self.cfg.use_mock or not self.cfg.base_url) else self.cfg.base_url
        self.lbl_dash_conn.setText(conn)
        self.lbl_conn.setText(conn)

        hist = load_history()
        if hist:
            h = hist[0]
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(h.ts_ms / 1000))
            self.lbl_dash_last.setText(f"{ts} · {h.task_type} · {h.label}")
        else:
            self.lbl_dash_last.setText("—")

    # -----------------------------
    # Image page
    # -----------------------------
    def _build_page_image(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(18, 18, 18, 18)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(14)

        # Left: preview card
        c1, v1, _ = self._card("图像输入与预览")
        toolbar = QHBoxLayout()
        self.btn_pick_image = QPushButton("选择图片")
        self.btn_pick_image.setProperty("ghost", True)
        self.btn_pick_image.clicked.connect(self._pick_image)
        toolbar.addWidget(self.btn_pick_image)

        self.btn_zoom_reset_img = QPushButton("重置缩放")
        self.btn_zoom_reset_img.setProperty("ghost", True)
        self.btn_zoom_reset_img.clicked.connect(lambda: self.view_image.reset_zoom())
        toolbar.addWidget(self.btn_zoom_reset_img)
        toolbar.addStretch(1)
        v1.addLayout(toolbar)

        from PySide6.QtWidgets import QGraphicsScene

        self.scene_image = QGraphicsScene()
        self.view_image = ZoomView()
        self.view_image.setScene(self.scene_image)
        self.view_image.setMinimumHeight(420)
        v1.addWidget(self.view_image, 1)

        self.lbl_img_hint = QLabel("提示：滚轮缩放；按住左键拖拽平移。")
        self.lbl_img_hint.setProperty("muted", True)
        v1.addWidget(self.lbl_img_hint)
        g.addWidget(c1, 0, 0, 2, 1)

        # Right: params card
        c2, v2, _ = self._card("推理参数")
        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(10)

        form.addWidget(self._muted("任务类型"), 0, 0)
        self.cmb_img_task = QComboBox()
        self.cmb_img_task.addItems([p["name"] for p in _TASK_PROFILES])
        self.cmb_img_task.currentIndexChanged.connect(self._on_image_task_changed)
        form.addWidget(self.cmb_img_task, 0, 1)

        form.addWidget(self._muted("模型（可选）"), 1, 0)
        self.inp_img_model = QLineEdit()
        self.inp_img_model.setPlaceholderText("例如：best.pt")
        form.addWidget(self.inp_img_model, 1, 1)

        form.addWidget(self._muted("conf"), 2, 0)
        self.sp_img_conf = QDoubleSpinBox()
        self.sp_img_conf.setRange(0.0, 1.0)
        self.sp_img_conf.setSingleStep(0.01)
        self.sp_img_conf.setValue(0.25)
        form.addWidget(self.sp_img_conf, 2, 1)

        form.addWidget(self._muted("iou"), 3, 0)
        self.sp_img_iou = QDoubleSpinBox()
        self.sp_img_iou.setRange(0.0, 1.0)
        self.sp_img_iou.setSingleStep(0.01)
        self.sp_img_iou.setValue(0.45)
        form.addWidget(self.sp_img_iou, 3, 1)

        form.addWidget(self._muted("显示"), 4, 0)
        self.cmb_img_labels = QComboBox()
        self.cmb_img_labels.addItems(["优先中文映射", "原始标签"])
        form.addWidget(self.cmb_img_labels, 4, 1)

        form.addWidget(self._muted("绘制模式"), 5, 0)
        self.cmb_img_draw_mode = QComboBox()
        self.cmb_img_draw_mode.addItems(["完整标注（框+标签）", "图例模式（框+侧栏图例）", "两者（框+标签+图例）"])
        self.cmb_img_draw_mode.setCurrentIndex(0)  # 默认 full
        self.cmb_img_draw_mode.currentIndexChanged.connect(lambda: self._rerender_image())
        form.addWidget(self.cmb_img_draw_mode, 5, 1)

        v2.addLayout(form)

        self._on_image_task_changed(0)  # 初始化模型/阈值（必须在所有控件创建之后）
        self.btn_run_image = QPushButton("开始推理")
        self.btn_run_image.clicked.connect(self._run_image)
        v2.addWidget(self.btn_run_image)

        self.btn_save_annot = QPushButton("保存标注图")
        self.btn_save_annot.setProperty("ghost", True)
        self.btn_save_annot.setEnabled(False)
        self.btn_save_annot.clicked.connect(self._save_annotated_image)
        v2.addWidget(self.btn_save_annot)

        self.lbl_img_status = QLabel("等待输入")
        self.lbl_img_status.setProperty("muted", True)
        v2.addWidget(self.lbl_img_status)

        g.addWidget(c2, 0, 1)

        # Right bottom: results table
        c3, v3, _ = self._card("检测结果")
        self.tbl_img = QTableWidget(0, 3)
        self.tbl_img.setHorizontalHeaderLabels(["标签", "置信度", "框(x1,y1,x2,y2)"])
        self.tbl_img.horizontalHeader().setStretchLastSection(True)
        v3.addWidget(self.tbl_img)
        g.addWidget(c3, 1, 1)

        # 图例面板
        self.img_legend_card, v4, _ = self._card("图例")
        self.img_legend_container = QVBoxLayout()
        self.img_legend_widget = QLabel("等待推理结果…")
        self.img_legend_widget.setProperty("muted", True)
        self.img_legend_container.addWidget(self.img_legend_widget)
        v4.addLayout(self.img_legend_container)
        g.addWidget(self.img_legend_card, 2, 1)
        self.img_legend_card.hide()

        g.setColumnStretch(0, 3)
        g.setColumnStretch(1, 2)

        self._img_path: str | None = None
        self._img_bgr: np.ndarray | None = None
        self._img_last_result: DetectResult | None = None
        return w

    def _on_image_task_changed(self, index: int) -> None:
        """任务类型切换时自动更新模型/阈值/标签映射（仅内存，不持久化）。"""
        profile = _TASK_PROFILES[index]
        self.inp_img_model.setText(profile["model"])
        self.sp_img_conf.setValue(profile["conf"])
        self.sp_img_iou.setValue(profile["iou"])
        # 更新内存中的标签映射（不写 QSettings，避免覆盖用户手动保存的映射）
        import json
        self._task_labels = profile["labels"]
        self.cfg = AppSettings(
            base_url=self.cfg.base_url,
            use_mock=self.cfg.use_mock,
            timeout_ms=self.cfg.timeout_ms,
            label_mapping_json=json.dumps(profile["labels"], ensure_ascii=False),
        )
        self.cmb_img_labels.setCurrentIndex(0)

    def _pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        bgr = cv2.imread(path)
        if bgr is None:
            QMessageBox.warning(self, "错误", "无法读取该图片文件")
            return
        self._img_path = path
        self._img_bgr = bgr
        self._img_last_result = None
        self.btn_save_annot.setEnabled(False)
        self._render_image_scene(bgr, None)
        self._set_img_table([])
        self.lbl_img_status.setText(f"已加载：{path}")

    def _img_draw_mode(self) -> str:
        """返回当前选择的绘制模式: full / legend / both。"""
        idx = self.cmb_img_draw_mode.currentIndex()
        return ["full", "legend", "both"][idx]

    def _rerender_image(self) -> None:
        """绘制模式切换时重新渲染当前图片。"""
        if self._img_bgr is not None:
            self._render_image_scene(self._img_bgr, self._img_last_result)

    def _render_image_scene(self, bgr: np.ndarray, result: DetectResult | None) -> None:
        from PySide6.QtGui import QPen, QColor
        from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsSimpleTextItem

        draw_mode = self._img_draw_mode()
        show_labels = draw_mode in ("full", "both")
        show_legend = draw_mode in ("legend", "both")

        self.scene_image.clear()
        qimg = bgr_to_qimage(bgr)
        pix = QPixmap.fromImage(qimg)
        pix_item = QGraphicsPixmapItem(pix)
        self.scene_image.addItem(pix_item)

        if result:
            label_map = self.cfg.label_mapping() if self.cmb_img_labels.currentIndex() == 0 else {}
            for i, d in enumerate(result.detections):
                x1, y1, x2, y2 = d.box
                color = _legend_color(i if d.label not in label_map else hash(d.label))
                pen = QPen(color)
                pen.setWidth(2)
                rect = QGraphicsRectItem(x1, y1, x2 - x1, y2 - y1)
                rect.setPen(pen)
                rect.setBrush(QColor(pen.color().red(), pen.color().green(), pen.color().blue(), 40))
                self.scene_image.addItem(rect)

                if show_labels:
                    label = label_map.get(d.label, d.label)
                    txt = QGraphicsSimpleTextItem(f"{label} {d.score:.3f}")
                    txt.setBrush(QColor(255, 255, 255))
                    txt.setPos(x1, max(0, y1 - 18))
                    self.scene_image.addItem(txt)

        self.view_image.fitInView(self.scene_image.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._update_image_legend(result, show_legend)

    def _update_image_legend(self, result: DetectResult | None, show_legend: bool) -> None:
        """更新图例面板显隐与内容。"""
        # 清理旧图例控件
        while self.img_legend_container.count():
            item = self.img_legend_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not show_legend:
            self.img_legend_card.hide()
            return

        self.img_legend_card.show()
        label_map = self.cfg.label_mapping() if self.cmb_img_labels.currentIndex() == 0 else {}

        if result is None or not result.detections:
            placeholder = QLabel("当前帧未检测到目标")
            placeholder.setProperty("muted", True)
            self.img_legend_container.addWidget(placeholder)
            self.img_legend_container.addWidget(QLabel("总计: 0"))
            return

        # 统计各类别
        stats: dict[str, int] = {}
        det_class_ids: dict[str, int] = {}
        for d in result.detections:
            display = label_map.get(d.label, d.label)
            stats[display] = stats.get(display, 0) + 1
            # 用 label 哈希作为颜色索引，确保同 label 同色
            det_class_ids[display] = abs(hash(d.label)) % 20

        legend = _build_legend_widget(stats, det_class_ids)
        self.img_legend_container.addWidget(legend)

    def _set_img_table(self, dets) -> None:
        self.tbl_img.setRowCount(len(dets))
        label_map = self.cfg.label_mapping() if self.cmb_img_labels.currentIndex() == 0 else {}
        for r, d in enumerate(dets):
            label = label_map.get(d.label, d.label)
            self.tbl_img.setItem(r, 0, QTableWidgetItem(label))
            self.tbl_img.setItem(r, 1, QTableWidgetItem(f"{d.score:.3f}"))
            x1, y1, x2, y2 = d.box
            self.tbl_img.setItem(r, 2, QTableWidgetItem(f"[{int(x1)},{int(y1)},{int(x2)},{int(y2)}]"))

    def _run_image(self) -> None:
        if self._img_bgr is None:
            QMessageBox.information(self, "提示", "请先选择一张图片")
            return
        self.lbl_img_status.setText("推理中…")
        self.btn_run_image.setEnabled(False)
        try:
            res = self.detector.detect_bgr(
                frame_bgr=self._img_bgr,
                conf=float(self.sp_img_conf.value()),
                iou=float(self.sp_img_iou.value()),
                model=self.inp_img_model.text().strip() or None,
                extra={
                    "sourceType": "image",
                    "taskType": _TASK_PROFILES[self.cmb_img_task.currentIndex()]["id"],
                },
            )
            self._img_last_result = res
            self._render_image_scene(self._img_bgr, res)
            self._set_img_table(res.detections)
            self.btn_save_annot.setEnabled(True)
            self.lbl_img_status.setText(f"完成：{len(res.detections)} 个目标 · {res.elapsed_ms}ms · {res.engine}")
            push_history(
                HistoryItem(
                    ts_ms=now_ms(),
                    task_type="图像检测",
                    label=(self._img_path or "image"),
                    engine=res.engine,
                    elapsed_ms=res.elapsed_ms,
                    det_count=len(res.detections),
                )
            )
            self._refresh_dashboard()
        except Exception as e:
            QMessageBox.warning(self, "推理失败", str(e))
            self.lbl_img_status.setText("推理失败")
        finally:
            self.btn_run_image.setEnabled(True)

    def _save_annotated_image(self) -> None:
        if self._img_bgr is None or self._img_last_result is None:
            return
        out_path, _ = QFileDialog.getSaveFileName(self, "保存标注图", "annotated.png", "PNG (*.png);;JPG (*.jpg *.jpeg)")
        if not out_path:
            return
        img = self._img_bgr.copy()
        label_map = self.cfg.label_mapping() if self.cmb_img_labels.currentIndex() == 0 else {}
        for i, d in enumerate(self._img_last_result.detections):
            x1, y1, x2, y2 = map(int, d.box)
            color = tuple(int(x) for x in np.random.default_rng(i).integers(80, 220, size=3))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = label_map.get(d.label, d.label)
            cv2.putText(img, f"{label} {d.score:.3f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        ok = cv2.imwrite(out_path, img)
        if ok:
            QMessageBox.information(self, "已保存", f"已保存到：{out_path}")
        else:
            QMessageBox.warning(self, "失败", "保存失败")

    # -----------------------------
    # Stream page (video/camera)
    # -----------------------------
    def _build_page_stream(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(18, 18, 18, 18)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(14)

        c1, v1, _ = self._card("输入源与预览（缩放/拖拽）")
        toolbar = QHBoxLayout()
        self.btn_pick_video = QPushButton("选择视频")
        self.btn_pick_video.setProperty("ghost", True)
        self.btn_pick_video.clicked.connect(self._pick_video)
        toolbar.addWidget(self.btn_pick_video)

        self.btn_open_camera = QPushButton("打开摄像头")
        self.btn_open_camera.setProperty("ghost", True)
        self.btn_open_camera.clicked.connect(self._open_camera)
        toolbar.addWidget(self.btn_open_camera)

        self.btn_pause_video = QPushButton("暂停")
        self.btn_pause_video.setProperty("ghost", True)
        self.btn_pause_video.setEnabled(False)
        self.btn_pause_video.clicked.connect(self._toggle_video_pause)
        toolbar.addWidget(self.btn_pause_video)

        self.btn_stop_stream = QPushButton("停止输入源")
        self.btn_stop_stream.setProperty("ghost", True)
        self.btn_stop_stream.clicked.connect(self._stop_stream)
        toolbar.addWidget(self.btn_stop_stream)

        self.btn_zoom_reset_stream = QPushButton("重置缩放")
        self.btn_zoom_reset_stream.setProperty("ghost", True)
        self.btn_zoom_reset_stream.clicked.connect(self._reset_stream_zoom)
        toolbar.addWidget(self.btn_zoom_reset_stream)

        toolbar.addStretch(1)
        v1.addLayout(toolbar)

        from PySide6.QtWidgets import QGraphicsScene

        self.scene_stream = QGraphicsScene()
        self.view_stream = ZoomView()
        self.view_stream.setScene(self.scene_stream)
        self.view_stream.setMinimumHeight(420)
        v1.addWidget(self.view_stream, 1)

        self.lbl_stream_status = QLabel("等待输入源")
        self.lbl_stream_status.setProperty("muted", True)
        v1.addWidget(self.lbl_stream_status)
        g.addWidget(c1, 0, 0, 2, 1)

        # Controls
        c2, v2, _ = self._card("推理控制")
        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(10)

        form.addWidget(self._muted("任务类型"), 0, 0)
        self.cmb_stream_task = QComboBox()
        self.cmb_stream_task.addItems([p["name"] for p in _TASK_PROFILES])
        self.cmb_stream_task.currentIndexChanged.connect(self._on_stream_task_changed)
        form.addWidget(self.cmb_stream_task, 0, 1)

        form.addWidget(self._muted("模型（可选）"), 1, 0)
        self.inp_stream_model = QLineEdit()
        self.inp_stream_model.setPlaceholderText("例如：best.pt")
        form.addWidget(self.inp_stream_model, 1, 1)

        form.addWidget(self._muted("检测间隔(ms)"), 2, 0)
        self.sp_stream_interval = QSpinBox()
        self.sp_stream_interval.setRange(150, 10000)
        self.sp_stream_interval.setSingleStep(50)
        self.sp_stream_interval.setValue(800)
        form.addWidget(self.sp_stream_interval, 2, 1)

        form.addWidget(self._muted("conf"), 3, 0)
        self.sp_stream_conf = QDoubleSpinBox()
        self.sp_stream_conf.setRange(0.0, 1.0)
        self.sp_stream_conf.setSingleStep(0.01)
        self.sp_stream_conf.setValue(0.25)
        form.addWidget(self.sp_stream_conf, 3, 1)

        form.addWidget(self._muted("iou"), 4, 0)
        self.sp_stream_iou = QDoubleSpinBox()
        self.sp_stream_iou.setRange(0.0, 1.0)
        self.sp_stream_iou.setSingleStep(0.01)
        self.sp_stream_iou.setValue(0.45)
        form.addWidget(self.sp_stream_iou, 4, 1)

        form.addWidget(self._muted("机位类型"), 5, 0)
        self.cmb_stream_shot_mode = QComboBox()
        self.cmb_stream_shot_mode.addItems(["固定机位（机位位置不变）", "非固定（运动机位）"])
        form.addWidget(self.cmb_stream_shot_mode, 5, 1)

        form.addWidget(self._muted("显示"), 6, 0)
        self.cmb_stream_labels = QComboBox()
        self.cmb_stream_labels.addItems(["优先中文映射", "原始标签"])
        form.addWidget(self.cmb_stream_labels, 6, 1)

        form.addWidget(self._muted("绘制模式"), 7, 0)
        self.cmb_stream_draw_mode = QComboBox()
        self.cmb_stream_draw_mode.addItems(["完整标注（框+标签）", "图例模式（框+侧栏图例）", "两者（框+标签+图例）"])
        self.cmb_stream_draw_mode.setCurrentIndex(1)  # 默认 legend
        self.cmb_stream_draw_mode.currentIndexChanged.connect(self._rerender_stream)
        form.addWidget(self.cmb_stream_draw_mode, 7, 1)
        v2.addLayout(form)

        self._on_stream_task_changed(0)  # 初始化模型/阈值（必须在控件创建之后）

        btn_row = QHBoxLayout()
        self.btn_start_infer = QPushButton("开始推理")
        self.btn_start_infer.clicked.connect(self._start_stream_infer)
        btn_row.addWidget(self.btn_start_infer)

        self.btn_stop_infer = QPushButton("停止推理")
        self.btn_stop_infer.setProperty("ghost", True)
        self.btn_stop_infer.clicked.connect(self._stop_stream_infer)
        btn_row.addWidget(self.btn_stop_infer)
        v2.addLayout(btn_row)

        self.lbl_stream_summary = QLabel("—")
        self.lbl_stream_summary.setProperty("muted", True)
        v2.addWidget(self.lbl_stream_summary)
        g.addWidget(c2, 0, 1)

        # Results
        c3, v3, _ = self._card("当前帧检测结果")
        self.tbl_stream = QTableWidget(0, 3)
        self.tbl_stream.setHorizontalHeaderLabels(["标签", "置信度", "框(x1,y1,x2,y2)"])
        self.tbl_stream.horizontalHeader().setStretchLastSection(True)
        v3.addWidget(self.tbl_stream)
        g.addWidget(c3, 1, 1)

        # 图例面板
        self.stream_legend_card, v4, _ = self._card("图例")
        self.stream_legend_container = QVBoxLayout()
        self.stream_legend_widget = QLabel("等待推理结果…")
        self.stream_legend_widget.setProperty("muted", True)
        self.stream_legend_container.addWidget(self.stream_legend_widget)
        v4.addLayout(self.stream_legend_container)
        g.addWidget(self.stream_legend_card, 2, 1)
        self.stream_legend_card.hide()

        g.setColumnStretch(0, 3)
        g.setColumnStretch(1, 2)
        self._set_stream_controls_enabled(False)
        return w

    def _set_stream_controls_enabled(self, enabled: bool) -> None:
        self.btn_start_infer.setEnabled(enabled)
        self.btn_stop_infer.setEnabled(enabled)

    def _on_stream_task_changed(self, index: int) -> None:
        """任务类型切换时自动更新模型/阈值/标签映射（仅内存，不持久化）。"""
        profile = _TASK_PROFILES[index]
        self.inp_stream_model.setText(profile["model"])
        self.sp_stream_conf.setValue(profile["conf"])
        self.sp_stream_iou.setValue(profile["iou"])
        import json
        self.cfg = AppSettings(
            base_url=self.cfg.base_url,
            use_mock=self.cfg.use_mock,
            timeout_ms=self.cfg.timeout_ms,
            label_mapping_json=json.dumps(profile["labels"], ensure_ascii=False),
        )
        self.cmb_stream_labels.setCurrentIndex(0)

    def _pick_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.mov *.avi *.mkv)")
        if not path:
            return
        self._start_stream(source=path, is_camera=False)

    def _open_camera(self) -> None:
        # 默认摄像头 0；需要多摄像头可做成下拉选择
        self._start_stream(source="0", is_camera=True)

    def _toggle_video_pause(self) -> None:
        if self._stream_worker is None:
            return
        # 摄像头模式不提供暂停
        if self._stream_worker.cfg.is_camera:
            QMessageBox.information(self, "提示", "实时推理不支持暂停")
            return
        self._video_paused = not self._video_paused
        self._stream_worker.set_paused(self._video_paused)
        self.btn_pause_video.setText("继续" if self._video_paused else "暂停")
        self.lbl_stream_status.setText("视频已暂停" if self._video_paused else "输入源已就绪")

    def _start_stream(self, source: str, is_camera: bool) -> None:
        self._stop_stream()
        self._stream_last_result = None
        self._stream_last_frame = None
        self._set_stream_table([])
        self.lbl_stream_summary.setText("—")
        self._video_paused = False
        self.btn_pause_video.setText("暂停")
        self.btn_pause_video.setEnabled(not is_camera)
        self._stream_need_fit = True
        self._stream_pixmap_item = None
        self._stream_overlay_items = []
        try:
            self.scene_stream.clear()
        except Exception:
            pass

        shot_mode = "fixed" if self.cmb_stream_shot_mode.currentIndex() == 0 else "mobile"
        cfg = StreamConfig(
            source=source,
            is_camera=is_camera,
            interval_ms=int(self.sp_stream_interval.value()),
            conf=float(self.sp_stream_conf.value()),
            iou=float(self.sp_stream_iou.value()),
            model=self.inp_stream_model.text().strip() or None,
            source_type="camera" if is_camera else "video",
            shot_mode=shot_mode,
            task_type=_TASK_PROFILES[self.cmb_stream_task.currentIndex()]["id"],
        )
        worker = StreamWorker(self.detector, cfg)
        worker.frameReady.connect(self._on_stream_frame)
        worker.resultReady.connect(self._on_stream_result)
        worker.statusChanged.connect(self.lbl_stream_status.setText)
        self._stream_worker = worker
        worker.start()
        self._set_stream_controls_enabled(True)
        self.lbl_stream_status.setText("启动中…")

    def _stop_stream(self) -> None:
        if self._stream_worker is not None:
            self._stream_worker.request_stop()
            self._stream_worker.wait(800)
            self._stream_worker = None
        self.lbl_stream_status.setText("已停止")
        self._set_stream_controls_enabled(False)
        self.btn_pause_video.setEnabled(False)
        self._video_paused = False
        self.btn_pause_video.setText("暂停")
        self._stream_need_fit = True
        self._stream_pixmap_item = None
        self._stream_overlay_items = []
        self._update_stream_legend(None, False)

    def _start_stream_infer(self) -> None:
        if self._stream_worker is None:
            QMessageBox.information(self, "提示", "请先打开视频或摄像头")
            return
        # 更新 worker cfg（最小实现：重启 worker 以应用参数）
        src = self._stream_worker.cfg.source
        is_cam = self._stream_worker.cfg.is_camera
        self._start_stream(source=src, is_camera=is_cam)
        if self._stream_worker:
            self._stream_worker.set_infer(True)
        self.lbl_stream_status.setText("推理启动中…")

    def _stop_stream_infer(self) -> None:
        if self._stream_worker:
            self._stream_worker.set_infer(False)
        self.lbl_stream_status.setText("推理已停止")

    def _stream_draw_mode(self) -> str:
        """返回当前选择的绘制模式: full / legend / both。"""
        idx = self.cmb_stream_draw_mode.currentIndex()
        return ["full", "legend", "both"][idx]

    def _rerender_stream(self) -> None:
        """绘制模式切换时用最近一帧重新渲染。"""
        if self._stream_last_frame is not None:
            self._render_stream_scene(self._stream_last_frame, self._stream_last_result)

    def _on_stream_frame(self, frame_bgr: np.ndarray) -> None:
        self._stream_last_frame = frame_bgr
        self._render_stream_scene(frame_bgr, self._stream_last_result)

    def _on_stream_result(self, res: DetectResult) -> None:
        self._stream_last_result = res
        self._set_stream_table(res.detections)
        show_legend = self._stream_draw_mode() in ("legend", "both")
        self._update_stream_legend(res, show_legend)
        self.lbl_stream_summary.setText(f"{len(res.detections)} 个目标 · {res.elapsed_ms}ms · {res.engine}")
        push_history(
            HistoryItem(
                ts_ms=now_ms(),
                task_type="实时推理" if (self._stream_worker and self._stream_worker.cfg.is_camera) else "视频推理",
                label=(self._stream_worker.cfg.source if self._stream_worker else "stream"),
                engine=res.engine,
                elapsed_ms=res.elapsed_ms,
                det_count=len(res.detections),
            )
        )
        self._refresh_dashboard()

    def _update_stream_legend(self, result: DetectResult | None, show_legend: bool) -> None:
        """更新流推理图例面板显隐与内容。"""
        while self.stream_legend_container.count():
            item = self.stream_legend_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not show_legend:
            self.stream_legend_card.hide()
            return

        self.stream_legend_card.show()
        label_map = self.cfg.label_mapping() if self.cmb_stream_labels.currentIndex() == 0 else {}

        if result is None or not result.detections:
            placeholder = QLabel("当前帧未检测到目标")
            placeholder.setProperty("muted", True)
            self.stream_legend_container.addWidget(placeholder)
            self.stream_legend_container.addWidget(QLabel("总计: 0"))
            return

        stats: dict[str, int] = {}
        det_class_ids: dict[str, int] = {}
        for d in result.detections:
            display = label_map.get(d.label, d.label)
            stats[display] = stats.get(display, 0) + 1
            det_class_ids[display] = abs(hash(d.label)) % 20

        legend = _build_legend_widget(stats, det_class_ids)
        self.stream_legend_container.addWidget(legend)

    def _render_stream_scene(self, bgr: np.ndarray, result: DetectResult | None) -> None:
        """
        关键修复：
        - 之前每帧 `scene.clear()` + `fitInView()`，会把用户的缩放/平移强制重置回"适应窗口"。
        - 现在改为：保留 view 的 transform，只更新 pixmap；仅首次帧（或用户点击"重置缩放"）才 fit 一次。
        """
        from PySide6.QtGui import QPen, QColor
        from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsSimpleTextItem

        draw_mode = self._stream_draw_mode()
        show_labels = draw_mode in ("full", "both")

        qimg = bgr_to_qimage(bgr)
        pix = QPixmap.fromImage(qimg)

        if self._stream_pixmap_item is None:
            self.scene_stream.clear()
            self._stream_pixmap_item = QGraphicsPixmapItem(pix)
            self.scene_stream.addItem(self._stream_pixmap_item)
            self._stream_overlay_items = []
            self._stream_need_fit = True
        else:
            self._stream_pixmap_item.setPixmap(pix)

        # 清理上一帧叠加层（不清 pixmap）
        for it in self._stream_overlay_items:
            try:
                self.scene_stream.removeItem(it)
            except Exception:
                pass
        self._stream_overlay_items = []

        if result:
            label_map = self.cfg.label_mapping() if self.cmb_stream_labels.currentIndex() == 0 else {}
            for i, d in enumerate(result.detections):
                x1, y1, x2, y2 = d.box
                color = _legend_color(hash(d.label) % 20)
                pen = QPen(color)
                pen.setWidth(2)
                rect = QGraphicsRectItem(x1, y1, x2 - x1, y2 - y1)
                rect.setPen(pen)
                rect.setBrush(QColor(pen.color().red(), pen.color().green(), pen.color().blue(), 40))
                self.scene_stream.addItem(rect)
                self._stream_overlay_items.append(rect)

                if show_labels:
                    label = label_map.get(d.label, d.label)
                    txt = QGraphicsSimpleTextItem(f"{label} {d.score:.3f}")
                    txt.setBrush(QColor(255, 255, 255))
                    txt.setPos(x1, max(0, y1 - 18))
                    self.scene_stream.addItem(txt)
                    self._stream_overlay_items.append(txt)

        if self._stream_need_fit:
            self.view_stream.fitInView(self.scene_stream.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._stream_need_fit = False

    def _reset_stream_zoom(self) -> None:
        # 重置缩放时，恢复默认变换并重新适配一次视图
        self.view_stream.reset_zoom()
        self._stream_need_fit = True
        if self._stream_pixmap_item is not None:
            self.view_stream.fitInView(self.scene_stream.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._stream_need_fit = False

    def _set_stream_table(self, dets) -> None:
        self.tbl_stream.setRowCount(len(dets))
        label_map = self.cfg.label_mapping() if self.cmb_stream_labels.currentIndex() == 0 else {}
        for r, d in enumerate(dets):
            label = label_map.get(d.label, d.label)
            self.tbl_stream.setItem(r, 0, QTableWidgetItem(label))
            self.tbl_stream.setItem(r, 1, QTableWidgetItem(f"{d.score:.3f}"))
            x1, y1, x2, y2 = d.box
            self.tbl_stream.setItem(r, 2, QTableWidgetItem(f"[{int(x1)},{int(y1)},{int(x2)},{int(y2)}]"))

    # -----------------------------
    # History
    # -----------------------------
    def _build_page_history(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(18, 18, 18, 18)
        v.setSpacing(12)

        c, cv, _ = self._card("历史记录（本地）")
        self.tbl_history = QTableWidget(0, 6)
        self.tbl_history.setHorizontalHeaderLabels(["时间", "类型", "标签", "引擎", "检测数", "耗时(ms)"])
        self.tbl_history.horizontalHeader().setStretchLastSection(True)
        cv.addWidget(self.tbl_history)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_clear = QPushButton("清空历史")
        btn_clear.setProperty("danger", True)
        btn_clear.clicked.connect(self._clear_history)
        btns.addWidget(btn_clear)
        cv.addLayout(btns)

        v.addWidget(c, 1)
        return w

    def _refresh_history_table(self) -> None:
        hist = load_history()
        self.tbl_history.setRowCount(len(hist))
        for r, h in enumerate(hist):
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(h.ts_ms / 1000))
            self.tbl_history.setItem(r, 0, QTableWidgetItem(ts))
            self.tbl_history.setItem(r, 1, QTableWidgetItem(h.task_type))
            self.tbl_history.setItem(r, 2, QTableWidgetItem(h.label))
            self.tbl_history.setItem(r, 3, QTableWidgetItem(h.engine))
            self.tbl_history.setItem(r, 4, QTableWidgetItem(str(h.det_count)))
            self.tbl_history.setItem(r, 5, QTableWidgetItem("" if h.elapsed_ms is None else str(h.elapsed_ms)))

    def _clear_history(self) -> None:
        clear_history()
        self._refresh_history_table()
        self._refresh_dashboard()

    # -----------------------------
    # Settings
    # -----------------------------
    def _build_page_settings(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(18, 18, 18, 18)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(14)

        c1, v1, _ = self._card("连接设置")
        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(10)

        form.addWidget(self._muted("Web API 基地址"), 0, 0)
        self.inp_base_url = QLineEdit()
        self.inp_base_url.setPlaceholderText("例如：http://127.0.0.1:8000（留空=Mock）")
        form.addWidget(self.inp_base_url, 0, 1)

        form.addWidget(self._muted("模式"), 1, 0)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["Mock（推荐：无后端时）", "真实后端"])
        form.addWidget(self.cmb_mode, 1, 1)

        form.addWidget(self._muted("请求超时(ms)"), 2, 0)
        self.sp_timeout = QSpinBox()
        self.sp_timeout.setRange(1000, 600000)
        self.sp_timeout.setSingleStep(500)
        form.addWidget(self.sp_timeout, 2, 1)

        form.addWidget(self._muted("标签映射(JSON)"), 3, 0)
        self.txt_label_map = QTextEdit()
        self.txt_label_map.setMinimumHeight(140)
        form.addWidget(self.txt_label_map, 3, 1)

        v1.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_reset = QPushButton("恢复默认")
        btn_reset.setProperty("ghost", True)
        btn_reset.clicked.connect(self._reset_settings)
        btns.addWidget(btn_reset)

        btn_save = QPushButton("保存")
        btn_save.clicked.connect(self._save_settings_from_form)
        btns.addWidget(btn_save)
        v1.addLayout(btns)

        g.addWidget(c1, 0, 0)

        c2, v2, _ = self._card("说明")
        info = QLabel(
            "建议先启用 Mock 模式验证 UI 流程。\n"
            "如果后端已实现单图接口（/api/v1/infer/image），视频与摄像头推理会通过'抽帧→单图接口'方式联通。\n"
            "摄像头/视频属于高频输入，建议后续在 web-backend 中扩展专门的实时/视频接口。"
        )
        info.setProperty("muted", True)
        info.setWordWrap(True)
        v2.addWidget(info)
        g.addWidget(c2, 0, 1)

        g.setColumnStretch(0, 3)
        g.setColumnStretch(1, 2)
        return w

    def _load_settings_to_form(self) -> None:
        self.inp_base_url.setText(self.cfg.base_url)
        self.cmb_mode.setCurrentIndex(0 if self.cfg.use_mock or not self.cfg.base_url else 1)
        self.sp_timeout.setValue(int(self.cfg.timeout_ms))
        self.txt_label_map.setPlainText(self.cfg.label_mapping_json)

    def _reset_settings(self) -> None:
        self.cfg = AppSettings()
        self._load_settings_to_form()

    def _save_settings_from_form(self) -> None:
        base_url = self.inp_base_url.text().strip()
        mode_idx = int(self.cmb_mode.currentIndex())
        use_mock = True if mode_idx == 0 else False
        timeout_ms = int(self.sp_timeout.value())
        label_json = self.txt_label_map.toPlainText().strip() or "{}"

        try:
            obj = json.loads(label_json)
            if not isinstance(obj, dict):
                raise ValueError("必须是 JSON 对象")
        except Exception as e:
            QMessageBox.warning(self, "保存失败", f"标签映射不是合法 JSON：{e}")
            return

        self.cfg = AppSettings(
            base_url=base_url,
            use_mock=use_mock or (not base_url),
            timeout_ms=timeout_ms,
            label_mapping_json=label_json,
        )
        save_settings(self.cfg)
        self.detector = build_detector(base_url=self.cfg.base_url, use_mock=self.cfg.use_mock, timeout_ms=self.cfg.timeout_ms)
        self.lbl_conn.setText("Mock" if (self.cfg.use_mock or not self.cfg.base_url) else self.cfg.base_url)
        QMessageBox.information(self, "已保存", "设置已保存")
        self._refresh_dashboard()

    # -----------------------------
    # About
    # -----------------------------
    def _build_page_about(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(18, 18, 18, 18)
        v.setSpacing(12)

        c1, v1, _ = self._card("已实现能力（桌面端）")
        t1 = QLabel(
            "• 图像检测：选择图片 → 推理 → 绘制框 → 保存标注图\n"
            "• 视频推理：本地视频抽帧推理\n"
            "• 摄像头实时推理：摄像头抽帧推理\n"
            "• 统一缩放：滚轮缩放 + 拖拽平移 + 一键重置\n"
            "• Mock/后端：无后端时 Mock；有后端时调用 /api/v1/infer/image"
        )
        t1.setProperty("muted", True)
        t1.setWordWrap(True)
        v1.addWidget(t1)
        v.addWidget(c1)

        c2, v2, _ = self._card("与架构文档的一致性")
        t2 = QLabel(
            "本桌面端遵循'引擎—界面分离'设计：\n"
            "• 业务能力归属 apps/platform（引擎层）\n"
            "• 桌面端 apps/desktop 只做 UI/交互/可视化与胶水层\n"
            "后续可通过引擎的 OutputSink/hooks 进一步实现更高性能的实时推理渲染。"
        )
        t2.setProperty("muted", True)
        t2.setWordWrap(True)
        v2.addWidget(t2)
        v.addWidget(c2)

        v.addStretch(1)
        return w

    def closeEvent(self, event) -> None:
        self._stop_stream()
        super().closeEvent(event)
