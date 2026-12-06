from __future__ import annotations

from PySide6.QtCore import Qt, QPoint
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QGraphicsView


class ZoomView(QGraphicsView):
    """
    专业 GUI 常见交互：
    - 滚轮缩放（以鼠标为中心）
    - 按住左键拖拽平移
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setRenderHints(self.renderHints())
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self._dragging = False
        self._last_pos = QPoint()

    def wheelEvent(self, event: QWheelEvent) -> None:
        # 需求：必须“鼠标滚轮 + 其他按键”才缩放（避免与滚动冲突）。
        # Windows/Linux：Ctrl；macOS：⌘(Meta)
        mods = event.modifiers()
        if not (mods & Qt.KeyboardModifier.ControlModifier or mods & Qt.KeyboardModifier.MetaModifier):
            return super().wheelEvent(event)
        angle = event.angleDelta().y()
        if angle == 0:
            return
        factor = 1.15 if angle > 0 else 1 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
        super().mouseReleaseEvent(event)

    def reset_zoom(self) -> None:
        self.resetTransform()
