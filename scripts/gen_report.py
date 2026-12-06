#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""生成 ODPlatform 停车位检测技术报告（Word 文档）."""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from datetime import date

doc = Document()

# ── 中文字体 ──
style = doc.styles['Normal']
font = style.font
font.name = '微软雅黑'
font.size = Pt(11)
style.element.rPr.rFonts.set(
    '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia',
    '微软雅黑',
)

for level in range(1, 4):
    hs = doc.styles[f'Heading {level}']
    hs.font.name = '微软雅黑'
    hs.font.color.rgb = RGBColor(0, 51, 102)
    hs.element.rPr.rFonts.set(
        '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia',
        '微软雅黑',
    )


def add_code(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Consolas'
    run.font.size = Pt(9.5)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)


def add_table(headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.bold = True
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            table.rows[r + 1].cells[c].text = str(val)
    doc.add_paragraph()
    return table


# ══════════════════════════════════════════════════════════════
# 封面
# ══════════════════════════════════════════════════════════════
for _ in range(4):
    doc.add_paragraph()

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('ODPlatform 停车位检测系统')
run.font.size = Pt(26)
run.font.bold = True
run.font.color.rgb = RGBColor(0, 51, 102)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('技术报告 & 落地应用方案')
run.font.size = Pt(16)
run.font.color.rgb = RGBColor(80, 80, 80)

doc.add_paragraph()
doc.add_paragraph()
info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
info.add_run(f'日期：{date.today().strftime("%Y年%m月%d日")}').font.size = Pt(12)
info2 = doc.add_paragraph()
info2.alignment = WD_ALIGN_PARAGRAPH.CENTER
info2.add_run('数据集：PKLot（车位占用检测）').font.size = Pt(12)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════
# 1. 项目概述
# ══════════════════════════════════════════════════════════════
doc.add_heading('1. 项目概述', 1)
doc.add_paragraph(
    'ODPlatform 是一个通用目标检测开发平台，当前聚焦于停车位占用检测场景。'
    '系统基于 YOLO 深度学习模型，覆盖从数据集预处理、模型训练、质量验证到实时推理的完整生命周期。'
    '核心数据集 PKLot 包含 12,416 张停车场图像，按 8:1:1 划分为训练集（9,932）、'
    '验证集（1,242）和测试集（1,242），检测目标为两类：空车位（space-empty）和已占用车位（space-occupied）。'
)

doc.add_heading('2. 系统架构', 1)
doc.add_paragraph(
    'ODPlatform 采用 Python 单体仓库（monorepo）架构，核心引擎位于 apps/platform/，'
    '各子系统以独立 Python 包组织，通过 SSoT（Single Source of Truth）路径模块统一管理文件系统布局。'
)

add_table(
    ['子系统', '路径', '核心功能'],
    [
        ['数据流水线', 'data_pipeline/', '多格式转换 → YOLO 格式 + 训练/验证/测试集划分'],
        ['数据质检', 'data_validation/', '只读校验：标签格式、框几何、类别平衡、图像完整性'],
        ['训练管理', 'training/', 'YOLO 模型训练编排：配置→训练→日志→权重归档'],
        ['模型评估', 'evaluation/', '验证/测试集上计算 mAP、Precision、Recall、F1'],
        ['实时推理', 'inference/', '多线程流水线：采集→推理→美化渲染→显示/存盘'],
        ['可视化引擎', 'visualization/', '圆角框 + 中文标签 + 图例面板 + 类别统计'],
        ['帧源抽象', 'frame_source/', '统一输入源：摄像头/视频/图片/RTSP + 线程化采集'],
        ['运行时配置', 'runtime_config/', 'Pydantic 配置模型：YAML + CLI + 环境变量三源合并'],
    ],
)

doc.add_heading('3. 可视化引擎增强（本次更新）', 1)

doc.add_heading('3.1 密集场景的图例模式', 2)
doc.add_paragraph(
    '停车位等密集检测场景中，传统方式在每个检测框上绘制文字标签会导致严重的标签重叠，'
    '遮挡检测目标，影响结果判读。本次新增了三种绘制模式：'
)

add_table(
    ['模式', '行为', '适用场景'],
    [
        ['full（默认）', '框 + 标签文字，兼容旧版行为', '一般场景'],
        ['legend（新增）', '纯彩色框 + 侧边图例面板，无标签文字', '密集场景推荐 ★'],
        ['both（新增）', '框 + 标签文字 + 图例面板', '需要同时看标签和统计'],
    ],
)

doc.add_paragraph('图例面板特性：')
for f in [
    '半透明深色背景，不遮挡画面主体',
    '颜色色块 → 类别名 → 计数，按检测数降序排列',
    '分隔线 + 总计行',
    '四个位置可选：右上（默认）/ 左上 / 右下 / 左下',
    '面板超出画面边界自动钳位',
]:
    doc.add_paragraph(f, style='List Bullet')

doc.add_heading('3.2 类别自动统计', 2)
doc.add_paragraph(
    '每次调用 viz.draw() 后，自动按显示名统计各类别检测数：'
)
add_code(
    'annotated = viz.draw(frame, detections, mode="legend")\n'
    'print(viz.last_stats)   # {"空车位": 12, "已占用": 47}\n'
    'print(viz.last_total)   # 59'
)

doc.add_heading('3.3 灵活的标签映射', 2)
doc.add_paragraph('支持三种方式配置英文→中文映射，按推荐度排序：')
add_table(
    ['方式', '改动位置', '说明'],
    [
        ['传参（推荐）', '不改任何文件', 'BeautifyVisualizer(labels=..., label_mapping={...})'],
        ['YAML 配置', 'infer_pipeline.yaml', '可视化段直接写 label_mapping 字典'],
        ['运行时注册', '不改源文件', 'register_batch({"dog": "狗", "cat": "猫"})'],
    ],
)

doc.add_heading('4. 实时推理管线', 1)
doc.add_paragraph(
    '系统实现了四级多线程实时推理流水线，'
    '支持摄像头、视频文件、图片文件夹、RTSP 流五种输入源：'
)

add_code(
    'odp-infer --source 0              # 摄像头实时检测\n'
    'odp-infer --source 0 --show        # 摄像头 + 弹窗显示\n'
    'odp-infer --source parking.mp4     # 视频文件推理\n'
    'odp-infer --source images/         # 图片文件夹批处理'
)

doc.add_paragraph('')
doc.add_paragraph(
    '四级流水线架构：reader 线程（读帧）→ 主线程（YOLO 推理 + 非阻塞派发）'
    '→ render 线程（美化绘制 + HUD 叠加）→ display 线程（imshow 显示）。'
    '各线程独立运行，采集侧采用 latest-wins 策略保证低延迟，'
    '显示线程与推理主线程完全解耦，避免 GUI 阻塞推理。'
)

add_table(
    ['层', '线程', '职责', '关键策略'],
    [
        ['1', 'reader 线程', '从帧源读取帧', 'latest-wins：消费慢时丢旧帧保延迟'],
        ['2', '主线程', 'YOLO 模型推理 + 派发', '批处理 + 非阻塞派发 + cancel 查询'],
        ['3', 'render 线程', '美化绘制 + HUD + 存盘', 'BeautifyVisualizer + Pillow 中文'],
        ['4', 'display 线程', 'imshow 显示 + 按键', 'pollKey 非阻塞，唯一碰 GUI 的线程'],
    ],
)

doc.add_heading('5. 当前能力总结', 1)

add_table(
    ['能力', '状态', '说明'],
    [
        ['YOLO 目标检测', '✅', 'PKLot 数据集，2 类别（空车位 / 已占用）'],
        ['模型训练', '✅', 'YOLO 训练编排 + 权重归档 + 日志'],
        ['模型评估', '✅', 'mAP / Precision / Recall / F1 / 每类 AP'],
        ['摄像头实时推理', '✅', '多线程流水线 + 帧率统计 + 暂停/恢复'],
        ['视频文件推理', '✅', '支持 mp4/avi 等格式'],
        ['RTSP 流推理', '✅', '网络摄像头流'],
        ['美化可视化', '✅', '圆角框 + 中文标签 + 图例面板 + 类别统计'],
        ['推理统计', '✅', '每帧各类检测数 + 总计（last_stats）'],
        ['目标跟踪', '❌', '需加 ByteTrack（区分过路车 / 停放车）'],
        ['车位分区管理', '❌', '需定义 ROI 区域'],
        ['数据推送', '❌', '需加 WebSocket → 前端/显示屏'],
    ],
)

doc.add_heading('6. 落地应用方向', 1)

doc.add_heading('6.1 停车引导屏（推荐优先级最高）', 2)
doc.add_paragraph(
    '停车场入口实时显示空车位数量和分布，引导车主去有空位的区域。'
    '基于现有能力最易实现，改动量最小。'
)

add_table(
    ['组件', '现有状态', '需新增'],
    [
        ['车位检测推理', '✅ 已就绪', '—'],
        ['实时类别统计', '✅ viz.last_stats', '—'],
        ['分区统计', '❌', '定义 ROI 区域多边形 + 框归属计算'],
        ['数据推送', '❌', 'WebSocket / MQTT 推送统计到前端'],
        ['仪表盘页面', '❌', 'HTML 页面：数字化显示 + 绿/红色条'],
    ],
)

doc.add_heading('6.2 违停检测', 2)
doc.add_paragraph(
    '检测停在非车位区域（消防通道、过道、禁停区）的车辆，自动产生告警。'
)

add_table(
    ['组件', '现有状态', '需新增'],
    [
        ['车辆检测', '✅', '—'],
        ['禁停区 ROI', '❌', '在画面中定义禁停多边形'],
        ['占用判定', '❌', '检测框与 ROI 的 IOU 计算'],
        ['告警推送', '❌', '钉钉/微信/声光报警联动'],
        ['持续跟踪 + 防抖', '❌', '同一违停超 N 分钟才报警'],
    ],
)

doc.add_heading('6.3 车位预约', 2)
doc.add_paragraph(
    'APP 上提前预约车位，摄像头确认车辆到场。'
    '复杂度最高，涉及后端服务、数据库、硬件联动。'
)

add_table(
    ['组件', '现有状态', '需新增'],
    [
        ['车位占用状态', '✅', '—'],
        ['车牌识别', '❌', 'LPRNet 或其他车牌识别模型'],
        ['后端服务', '❌', '用户系统 + 预约接口 + 状态管理'],
        ['数据库', '❌', '用户表 / 预约表 / 车位状态表'],
        ['用户端应用', '❌', 'APP / 小程序'],
        ['地锁/道闸', '❌', '硬件联动控制'],
    ],
)

doc.add_heading('7. 已知问题与解决方案', 1)

doc.add_heading('7.1 密集场景标签重叠', 2)
doc.add_paragraph(
    '问题：停车场车辆排列密集，ultralytics 原生可视化标签文字严重重叠，遮挡检测目标。'
)
doc.add_paragraph(
    '解决（已完成）：BeautifyVisualizer 新增 legend 模式，以纯彩色框替代文字标签，'
    '侧边图例面板展示颜色到类别的映射和各类计数。框采用圆角矩形，四角全圆角，视觉整洁。'
)

doc.add_heading('7.2 过路车误检', 2)
doc.add_paragraph(
    '问题：一辆过路车经过车位前，YOLO 在某几帧中将其误检为该车位被占用。'
    '单帧检测无法区分移动的过路车和静止的停放车。'
)
doc.add_paragraph('解决方案（待实现）：')
for item in [
    '目标跟踪（ByteTrack）：给每辆车分配 track_id，关联跨帧识别',
    '运动判定：计算同一 track_id 在多帧间的中心点位移',
    '状态机过滤：位移 > 阈值 → 过路车不计入占用；静止 > N 帧 → 确认停放',
    '推荐参数：跟踪窗口 30 帧，静止阈值车宽的 1/3，确认帧数 15 帧（约 0.5 秒）',
]:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('7.3 跨车位停车', 2)
doc.add_paragraph(
    '问题：一辆车停歪，车头在 A 车位、车尾在 B 车位。'
    '简单的"一个框对应一个车位"逻辑无法处理。'
)
doc.add_paragraph('解决方案（待实现）：')
for item in [
    '预先为每个车位定义独立的多边形 ROI 区域（真实车位线位置）',
    '对每个车位 ROI，计算与所有车辆检测框的 IOU',
    'IOU > 阈值（建议 0.3）→ 该车位被占用',
    '一辆车可能导致相邻两个车位同时标记为占用——这是正确的行为，符合实际情况',
]:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('8. 下一步建议', 1)

doc.add_heading('8.1 短期（1-2 周）—— 停车引导屏 MVP', 2)
for item in [
    '添加目标跟踪 → 解决过路车误检（改动量小，约半天）',
    '实现车位 ROI 分区统计 → 按区域汇总空/占数量',
    '搭建数据推送 + 仪表盘 → 一个 HTML 页面实时显示空车位数量',
    '部署到真实停车场摄像头验证效果',
]:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('8.2 中期（1-2 月）', 2)
for item in [
    '实现违停检测功能（ROI 多边形 + 持续跟踪 + 告警推送）',
    '优化密集场景检测精度（调整 conf/iou 阈值，可能微调模型）',
    '增加多摄像头支持，覆盖停车场不同角度',
    '搭建管理后台，提供历史数据查询和统计报表',
]:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('8.3 长期（3 月+）', 2)
for item in [
    '集成车牌识别（LPR），实现车位预约功能',
    '硬件联动：地锁控制、道闸控制',
    '扩展到路侧停车管理、交通流量统计等场景',
    '多项目部署标准化：配置文件模板 + 一键部署脚本',
]:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('9. 技术栈', 1)

add_table(
    ['层级', '技术选型'],
    [
        ['深度学习框架', 'PyTorch + Ultralytics (YOLO)'],
        ['运行时配置', 'Pydantic v2 + YAML'],
        ['图像处理', 'OpenCV + Pillow'],
        ['可视化', 'cv2 圆角矩形 + Pillow 批量中文文本渲染'],
        ['并发', 'threading（四级流水线）'],
        ['包管理', 'Hatchling (PEP 621)'],
        ['代码质量', 'Ruff（Lint）+ Mypy（类型检查）'],
        ['格式化', 'Black'],
    ],
)

doc.add_paragraph()

# ── 保存 ──
path = 'docs/ODPlatform_停车位检测技术报告.docx'
doc.save(path)
print(f'报告已保存：{path}')
