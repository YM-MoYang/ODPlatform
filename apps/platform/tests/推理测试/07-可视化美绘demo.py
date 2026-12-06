#!/usr/bin/env python
# @FileName  : 07-可视化美绘demo.py
# @Author    : 雨霓同学
# @Project   : ODPlatform
# @Function  : visualization 端到端美绘效果演示
"""跑一次完整的美化绘制,看效果。

不依赖摄像头和真实模型,用模拟检测结果验证可视化模块全部功能:
    - 圆角检测框(RoundedRect)
    - 中英文标签映射
    - 自定义颜色(color_mapping)
    - 自适应标签布局(ABOVE→INSIDE_TOP→BELOW)
    - 批量文本渲染(BGR 原生)
"""
import cv2
import numpy as np

from odp_platform.visualization import BeautifyVisualizer, Detection


def main():
    # ── 1. 类别 + 中文映射 + 颜色映射 ──────────────────────────
    labels = ["person", "car", "dog", "cat", "bicycle"]

    viz = BeautifyVisualizer(
        labels=labels,
        label_mapping={
            "person": "人员",
            "car": "汽车",
            "dog": "狗",
            "cat": "猫",
            "bicycle": "自行车",
        },
        color_mapping={
            "person": (0, 255, 0),      # 绿
            "car": (255, 100, 0),       # 天蓝
            "dog": (0, 100, 255),       # 红橙
            "cat": (255, 0, 255),       # 品红
        },
        default_color=(200, 200, 200),  # 灰(未指定颜色的用这项)
    )

    # ── 2. 构造 720p 测试图(深灰底) ──────────────────────────
    img = np.full((720, 1280, 3), 60, dtype=np.uint8)

    # ── 3. 构造 5 个模拟检测框,覆盖各种边界情况 ──────────────
    detections = [
        # 正常位置
        Detection(100, 100, 400, 500, "person", 0.92, 0),
        Detection(500, 200, 900, 600, "car", 0.87, 1),
        # 靠右边界 → 触发右对齐
        Detection(1100, 50, 1270, 180, "cat", 0.95, 3),
        # 靠顶部 → 触发 INSIDE_TOP
        Detection(950, 5, 1150, 60, "dog", 0.78, 2),
        # 靠底部 + 靠左边界
        Detection(50, 600, 250, 710, "bicycle", 0.65, 4),
        # 重叠框(测试标签不互相遮挡 — 注意 BeautifyVisualizer 不做碰撞检测)
        Detection(120, 120, 380, 480, "person", 0.55, 0),
    ]

    # ── 4. 美化绘制(显示中文标签) ─────────────────────────────
    annotated = viz.draw(img, detections, use_label_mapping=True)

    # ── 5. 显示 + 保存 ───────────────────────────────────────
    cv2.imshow("Visualization Demo", annotated)
    output_path = "demo_visualization.jpg"
    cv2.imwrite(output_path, annotated)
    print(f"已保存 {output_path}")
    print("按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
