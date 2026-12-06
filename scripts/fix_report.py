#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""修改实训总结报告。"""

from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml.ns import qn

doc = Document('docs/姓名_学号_学生实训总结报告.docx')


# ── 工具函数（用段落对象作锚点，不依赖 index）────────────────
def _find_heading(doc, keyword):
    for p in doc.paragraphs:
        if 'Heading' in p.style.name and keyword in p.text:
            return p
    return None


def _del_after(p_anchor, until_text=None):
    """删除 p_anchor 之后的所有段落，直到遇到包含 until_text 的 Heading."""
    to_del = []
    started = False
    for p in doc.paragraphs:
        if p._element is p_anchor._element:
            started = True
            continue
        if started:
            if until_text and 'Heading' in p.style.name and until_text in p.text:
                break
            to_del.append(p)
    for p in reversed(to_del):
        p._element.getparent().remove(p._element)


def _del_section(heading_p):
    """删除从 heading_p 开始到下一个同级别或更高级 Heading 为止的所有段落."""
    to_del = [heading_p]
    level = int(heading_p.style.name.split()[-1])
    started = False
    for p in doc.paragraphs:
        if p._element is heading_p._element:
            started = True
            continue
        if started:
            if 'Heading' in p.style.name:
                lvl = int(p.style.name.split()[-1])
                if lvl <= level:
                    break
            to_del.append(p)
    for p in reversed(to_del):
        p._element.getparent().remove(p._element)


def _add_heading(anchor_p, text, level=3):
    """在 anchor_p 之后插入 Heading，返回新段落."""
    new_p = doc.add_paragraph()
    new_p.style = doc.styles[f'Heading {level}']
    new_p.add_run(text)
    anchor_p._element.addnext(new_p._element)
    return new_p


def _add_body(anchor_p, text):
    """在 anchor_p 之后插入 Body Text，返回新段落."""
    new_p = doc.add_paragraph()
    new_p.style = doc.styles['Body Text']
    new_p.add_run(text)
    anchor_p._element.addnext(new_p._element)
    return new_p


def _add_list(anchor_p, text):
    """在 anchor_p 之后插入列表项."""
    new_p = doc.add_paragraph()
    new_p.style = doc.styles['List Paragraph']
    new_p.add_run(text)
    anchor_p._element.addnext(new_p._element)
    return new_p


def _add_code(anchor_p, text):
    """在 anchor_p 之后插入代码块."""
    new_p = doc.add_paragraph()
    new_p.style = doc.styles['Body Text']
    run = new_p.add_run(text)
    run.font.name = 'Consolas'
    run.font.size = Pt(9.5)
    anchor_p._element.addnext(new_p._element)
    return new_p


def _set_heading_text(p, text):
    """修改 Heading 的显示文本."""
    for run in p.runs:
        run.text = ''
    if p.runs:
        p.runs[0].text = text
    else:
        p.add_run(text)


# ══════════════════════════════════════════════════════════════
# 阶段 1：定位
# ══════════════════════════════════════════════════════════════
h1 = _find_heading(doc, '一')
h2 = _find_heading(doc, '二')
h3 = _find_heading(doc, '三')
h4 = _find_heading(doc, '四')
h5 = _find_heading(doc, '五')
h2_4 = _find_heading(doc, '功能设计分工')

# ══════════════════════════════════════════════════════════════
# 阶段 2：删除旧内容（从后往前）
# ══════════════════════════════════════════════════════════════

# 删除五的全部子内容
_del_after(h5)

# 删除四整章
_del_section(h4)

# 删除三的全部子内容
_del_after(h3, until_text='五')

# 删除二中除 2.4（功能设计分工）之外的全部子内容
# 三已经被删，所以直到 h2_4 为止
_del_after(h2, until_text='功能设计分工')
# 再删 h2_4 之后的直到下一个 Heading1
_del_after(h2_4, until_text='三')

# 删除一的全部子内容
_del_after(h1, until_text='二')


# ══════════════════════════════════════════════════════════════
# 阶段 3：写入新内容
# ══════════════════════════════════════════════════════════════

# ── 一、引言 ──
a = _add_heading(h1, '项目背景')
a = _add_body(a,
    '本实训项目"车位检测——基于YOLO的车辆识别系统"属于ODPlatform目标检测开发平台的核心应用场景。'
    '随着城市车辆保有量的持续增长，停车场管理面临日益严峻的挑战：车位利用率低、车主寻位时间长、违章停车难以监管。'
    '传统的停车场管理系统依赖地磁传感器或人工巡检，存在部署成本高、维护困难、无法实时监控等痛点。'
    '基于计算机视觉的智能停车管理系统以其低成本、高灵活性、信息丰富等优势，成为智慧城市和智能交通的重要发展方向。'
)
a = _add_body(a,
    '本项目的核心目标是训练一个基于YOLO深度学习模型的车位占用检测系统，'
    '能够通过普通监控摄像头实时识别停车场中每个车位的占用状态（空车位/已占用），'
    '并将检测结果以可视化方式呈现，为后续的停车引导、违停检测等应用提供基础能力。'
)

a = _add_heading(a, '任务概述')
a = _add_body(a,
    '本项目基于PKLot公开数据集，包含12,416张停车场监控图像，'
    '按8:1:1划分为训练集（9,932张）、验证集（1,242张）和测试集（1,242张），'
    '检测目标为两类：空车位（space-empty）和已占用车位（space-occupied）。'
)
a = _add_body(a, '开发任务覆盖目标检测的完整生命周期，包括以下几个核心环节：')
for item in [
    '数据流水线：将原始数据集转换为YOLO格式，并进行训练/验证/测试集的划分',
    '数据质检：对划分后的数据集进行只读校验，确保标签格式正确、框坐标合法、类别分布合理',
    '运行时配置子系统：设计Pydantic配置模型，实现YAML + CLI + 环境变量三源合并机制',
    '训练子系统：YOLO模型训练编排，覆盖配置加载、模型训练、日志记录、权重归档的完整流程',
    '评估子系统：在验证集和测试集上计算mAP、Precision、Recall、F1-Score等指标',
    '可视化引擎：实现圆角框、中文标签、图例面板、类别统计等美化绘制功能',
    '实时推理：搭建多线程四级流水线，支持摄像头、视频文件、图片文件夹、RTSP流等多种输入源',
]:
    a = _add_list(a, item)

a = _add_heading(a, '运行环境')
a = _add_body(a,
    '开发环境：Windows 11操作系统，VS Code作为开发工具，Python 3.10+为主要开发语言。'
    '深度学习框架使用PyTorch + Ultralytics（YOLO），图像处理使用OpenCV + Pillow。'
    '配置管理基于Pydantic v2 + YAML，代码质量保障使用Ruff（Lint）+ Mypy（类型检查）。'
    '训练硬件：NVIDIA GPU（推荐8GB+显存），推理部署在普通PC即可运行。'
)

# ── 二、项目设计 ──
a = _add_heading(h2, '设计思路')
a = _add_body(a, '项目设计遵循以下核心原则：')
for item in [
    '模块化设计：各子系统以独立Python包组织，通过SSoT路径模块统一管理文件系统布局，'
    '模块间低耦合、高内聚，新增功能只需创建新文件而不需修改已有代码',
    '插件化注册：数据转换器、质检项、配置源均采用装饰器注册 + 懒加载自动发现机制，扩展新能力时零修改注册中心',
    '配置驱动：所有运行时参数通过YAML配置文件管理，支持CLI参数和环境变量覆盖，Pydantic严格校验确保配置正确性',
    '多线程流水线：推理侧采用reader→推理→render→display四级线程架构，采集侧latest-wins策略保证实时性',
    '类型安全：全部函数带类型注解，Mypy静态检查，Pydantic运行时验证，双重保障',
]:
    a = _add_list(a, item)

a = _add_heading(a, '模块功能介绍')
a = _add_body(a, 'ODPlatform项目由以下核心子系统组成，各子系统职责明确、接口清晰：')
for item in [
    'common/：共享基础设施，包括路径管理、常量定义、日志配置、系统工具、中文字符串处理、性能计时器',
    'data_pipeline/：数据流水线，负责将原始数据集转换为YOLO格式并执行训练/验证/测试集划分，输出dataset.yaml',
    'data_validation/：数据质量校验，对数据集执行YAML schema、标签格式、框几何、类别平衡、图像完整性等只读检查',
    'runtime_config/：运行时配置子系统，Pydantic配置模型 + YAML/CLI/ENV三源合并 + 字段级溯源追踪',
    'training/：训练管理子系统，编排配置加载→权重解析→数据校验→训练→归档的完整训练流程',
    'evaluation/：模型评估子系统，加载训练权重，计算mAP/Precision/Recall/F1-Score等指标，支持每类AP排行',
    'inference/：实时推理子系统，多线程四级流水线，支持摄像头/视频/图片/RTSP多种输入源',
    'visualization/：可视化引擎，圆角框+Pillow中文+标签碰撞检测+图例面板+类别统计',
    'frame_source/：统一帧源抽象层，封装摄像头/视频/图片/RTSP，提供同步/线程化/异步三种采集接口',
]:
    a = _add_list(a, item)

a = _add_heading(a, '模块结构图')
a = _add_body(a, '各模块之间的依赖关系和调用流程如下：')
a = _add_body(a, (
    '                ┌──────────┐\n'
    '                │  common  │ ← 基础设施（所有模块依赖）\n'
    '                └────┬─────┘\n'
    '         ┌───────────┼───────────┐\n'
    '         ▼           ▼           ▼\n'
    '  ┌──────────┐ ┌──────────┐ ┌──────────┐\n'
    '  │ runtime  │ │  data_   │ │  data_   │\n'
    '  │ _config  │ │ pipeline │ │validation│\n'
    '  └────┬─────┘ └────┬─────┘ └──────────┘\n'
    '       │            │\n'
    '  ┌────┴────┐       ▼\n'
    '  ▼         ▼  ┌──────────┐\n'
    '┌──────┐┌──────┐│  data/   │ ← 数据集产出\n'
    '│train ││ eval │└──────────┘\n'
    '│(训练) ││(评估) │\n'
    '└──┬───┘└──┬───┘\n'
    '   │       │\n'
    '   ▼       ▼\n'
    '┌──────────────────────┐\n'
    '│  inference（推理引擎） │\n'
    '│  + visualization     │\n'
    '│  + frame_source      │\n'
    '└──────────────────────┘'
))

# ── 三、详细设计（只写 runtime_config / training / evaluation）──

# 3.1 runtime_config
a = _add_heading(h3, '运行时配置子系统（runtime_config）')
a = _add_body(a,
    '运行时配置子系统是ODPlatform的配置管理中心，负责定义、加载、合并和验证所有运行时的配置参数。'
    '其核心设计理念是"三源合并 + 严格校验 + 溯源追踪"，确保配置的正确性和可追溯性。'
    '本子系统由我独立设计并实现。'
)
a = _add_body(a, '3.1.1 配置模型设计')
a = _add_body(a, '配置模型基于Pydantic v2实现，采用三层继承结构：')
for item in [
    'BaseConfig：基础配置类，定义所有模式共享的公共字段，包括model、data、batch、imgsz、device、seed等。'
    '提供to_ultralytics_kwargs()方法将配置转换为ultralytics可接受的参数格式，'
    '以及审计快照序列化和敏感字段掩码功能。使用extra="forbid"严格拒绝拼写错误的字段名',
    'YOLOTrainConfig：训练配置，继承BaseConfig并添加训练特有字段（epochs、lr0、lrf、optimizer、augment等），'
    '共约40个字段，按功能分组管理（核心参数/输入配置/优化器/增强/早停/多GPU/输出配置/基础设置/任务特定）',
    'YOLOValConfig：验证配置，继承BaseConfig并添加验证特有字段（split、conf、iou、max_det、half、plots、save_json等），'
    '共约20个字段，按功能分组（核心参数/验证控制/评估设置/任务特定）。验证模式下task不传给ultralytics（从权重自动推断）',
    'YOLOInferConfig：推理配置，继承BaseConfig并添加推理特有字段（source、show、save、stream等）',
]:
    a = _add_list(a, item)

a = _add_body(a,
    '所有配置类均包含字段级验证器（field_validator）和跨字段验证器（model_validator），'
    '在构建实例时自动执行类型检查和业务规则校验，配置错误在启动阶段就能被及时发现。'
    '例如：split字段限定为train/val/test之一，task字段限定为detect/segment之一，'
    'segment专属参数在detect任务下会发出警告。'
)
a = _add_body(a, '3.1.2 配置加载与合并机制')
a = _add_body(a, '配置管理采用"多源加载 + 分层合并"的架构，支持三种配置来源：')
for item in [
    'YAML文件加载（YAMLLoader）：从配置文件读取参数，支持文件名自动从configs/runtimes/目录查找',
    'CLI参数加载（CLILoader）：从argparse.Namespace提取CLI参数字典，支持参数名映射和字段排除列表',
    '环境变量加载（EnvLoader）：从指定前缀（默认ODP_）的环境变量读取参数',
]:
    a = _add_list(a, item)

a = _add_body(a,
    'ConfigMerger合并器负责将多个配置源按优先级顺序合并：YAML → 环境变量 → CLI。'
    '支持shallow（浅层覆盖）和deep（深层递归合并）两种合并策略。'
    '启用track_sources时，每个字段的最终值都带有完整的溯源链（ConfigMetadata），'
    '可追溯其来自哪个配置源以及原始值，便于调试和审计。'
    '合并结果通过Pydantic的model_validate()进行严格验证，验证错误的消息中会注入溯源信息。'
)
a = _add_body(a,
    '对外提供三个一键构建函数：build_train_config()、build_val_config()、build_infer_config()，'
    '内部完成加载→合并→验证的完整流水线，调用方只需传入yaml_path和cli_args即可获得验证通过的配置对象。'
)

# 3.2 training
a = _add_heading(a, '训练子系统（training）')
a = _add_body(a,
    '训练子系统是ODPlatform的模型训练编排中心，负责将配置转化为实际训练任务并管理训练的完整生命周期。'
    '本子系统由我独立设计并实现。'
)
a = _add_body(a, '3.2.1 TrainService 编排器设计')
a = _add_body(a, 'TrainService是训练子系统的核心编排器，采用八阶段流水线架构：')
for item in [
    '阶段1 配置加载：调用build_train_config()完成YAML+CLI+ENV的三源合并与验证，输出YOLOTrainConfig实例',
    '阶段2 权重解析：解析模型权重路径，支持绝对路径、文件名（自动从CHECKPOINTS_DIR和pretrained目录查找）、'
    '以及yaml配置文件（从头训练）三种方式',
    '阶段3 数据集解析：解析数据集路径，支持绝对路径、相对路径、文件名和数据集名（自动从configs/datasets/查找dataset.yaml）',
    '阶段4 初始化日志：根据配置的试验名创建日志文件，日志目录跟随runs/<task>/<experiment_name>/结构',
    '阶段5 预训练数据校验（可选）：调用data_validation的validate_dataset()对训练数据进行只读校验，'
    '校验不通过则中止训练，避免在脏数据上浪费GPU时间',
    '阶段6 加载模型并训练：使用ultralytics YOLO加载模型，调用model.train()执行训练',
    '阶段7 归档权重：训练完成后将best.pt和last.pt归档到CHECKPOINTS_DIR，'
    '采用train-{task_id}-{timestamp}-{yolo_model}-{type}.pt命名规范，并记录元数据到train_record.json',
    '阶段8 返回结果：返回TrainResult（包含success、exit_code、run_dir、train_time、metrics等字段），'
    '控制台打印训练耗时和关键指标',
]:
    a = _add_list(a, item)

a = _add_body(a, '3.2.2 训练结果与指标')
a = _add_body(a,
    'TrainResult是训练服务的标准返回值，采用frozen dataclass设计，字段不可变，确保结果数据的一致性。'
    '包含以下核心信息：训练成功标志、退出码（0成功/1用户错误/2系统错误）、运行目录路径、'
    '训练耗时、最佳mAP值、模型路径、epoch数、以及错误信息（如有）。'
    '同时记录训练配置的审计快照（audit dict），包含所有配置字段的最终值和溯源信息。'
)

# 3.3 evaluation
a = _add_heading(a, '评估子系统（evaluation）')
a = _add_body(a,
    '评估子系统负责对训练产出的模型权重进行独立的验证和测试。'
    '与训练子系统高度同构，但遵循不同的设计纪律：权重解析优先从CHECKPOINTS_DIR查找；'
    '不产出训练档案（评估不产生权重）；使用build_val_config而非build_train_config。'
    '本子系统由我独立设计并实现。'
)
a = _add_body(a, '3.3.1 ValService 编排器设计')
a = _add_body(a,
    'ValService遵循与TrainService平行的八阶段流水线，与训练共享common全部基础设施，但做以下关键差异化处理：'
)
for item in [
    '权重解析优先CHECKPOINTS_DIR：resolve_model_path()优先在训练产出目录查找，找不到再到pretrained目录找',
    '使用build_val_config()而非build_train_config()：加载YOLOValConfig，split字段控制验证/测试集选择',
    '可选的数据预校验：通过no_pre_validate参数控制是否在评估前运行validate_dataset()，'
    '校验不通过则中止评估并返回exit_code=2',
    '调用model.val()执行验证：将YOLOValConfig转换为ultralytics kwargs，注入解析后的data路径，执行验证',
]:
    a = _add_list(a, item)

a = _add_body(a, '3.3.2 评估指标体系')
a = _add_body(a, 'ValMetrics是评估指标的结构化快照，采用frozen dataclass设计，包含以下指标维度：')
for item in [
    '整体指标：mAP@0.5（IoU阈值0.5时的平均精度）、mAP@0.5:0.95（IoU 0.5~0.95的平均精度）、'
    'Precision（精确率）、Recall（召回率）、F1-Score（P和R的调和平均）、Fitness（适应度分数）',
    '每类AP：PerClassAP记录每个类别的AP@0.5和AP@0.5:0.95，支持按mAP降序排列的排行表',
    '推理速度：ValSpeed记录预处理、推理、后处理、总计四段耗时（ms/image）',
    '中文化支持：评估报告支持"空车位"/"已占用"等中文类别名显示',
]:
    a = _add_list(a, item)

a = _add_body(a,
    'ValResult是评估服务的标准返回值，包含success、exit_code、metrics（ValMetrics）、'
    'run_dir（ultralytics输出目录）、val_time（总耗时秒数）等字段。'
    '对外提供evaluate_yolo()便捷函数，一行调用即可完成完整评估流程。'
)

a = _add_heading(a, '评估结果控制台输出')
a = _add_body(a,
    '评估结果以CJK感知表格打印到控制台，输出五个区块：基本信息（任务类型、模型权重、数据集、划分、时间戳）、'
    '整体指标（mAP@0.5、mAP@0.5:0.95、Precision、Recall、F1-Score、Fitness）、'
    '推理速度（预处理/推理/后处理/总计 ms/image）、每类AP排行表（按mAP@0.5:0.95降序排列）、'
    '汇总行（类别数 + mAP总结）。所有NaN值显示为"N/A"，表格对齐支持中文字符宽度计算。'
)

# ══════════════════════════════════════════════════════════════
# 阶段 4：四、心得感悟（改原五的标题）
# ══════════════════════════════════════════════════════════════
h5 = _find_heading(doc, '五')
if h5:
    _set_heading_text(h5, '四  心得感悟')

a = _add_heading(h5, '对 runtime_config 模块的感悟')
a = _add_body(a,
    '配置管理看似"不产出功能"，但它是整个系统的基石。设计runtime_config的经历让我深刻体会到：'
    '一个好的配置系统能大幅降低使用门槛、减少错误、提升开发效率。'
)
a = _add_body(a,
    '在设计过程中，我面临的最大挑战是如何在灵活性和安全性之间找到平衡。'
    '最初我采用简单的字典传递参数，但参数名拼错、类型错误等问题频繁出现，调试非常痛苦。'
    '引入Pydantic后，利用其严格的类型校验和extra="forbid"策略，配置错误在程序启动阶段就能被发现，'
    '避免了"跑了半小时训练才发现batch设错了"的尴尬。'
)
a = _add_body(a,
    'YAML + CLI + 环境变量三源合并的设计也让我学到了很多。'
    '不同场景对配置的需求不同：默认值适合快速上手，YAML适合版本控制和团队共享，'
    'CLI适合临时调整和自动化脚本，环境变量适合CI/CD和容器化部署。'
    'ConfigMerger的溯源追踪功能在调试配置冲突时特别有用——一眼就能看出某个字段的值来自哪个配置源。'
    '这个模块让我真正理解了"约定优于配置"和"显式优于隐式"的设计哲学。'
)

a = _add_heading(a, '对 training 模块的感悟')
a = _add_body(a,
    '训练子系统是让我第一次把"模块编排"这个抽象概念落地为具体代码的经历。'
    'TrainService的八阶段流水线设计教会我：一个可靠的系统不是把所有逻辑堆在一起，'
    '而是把复杂流程拆解为独立、可验证、可重试的阶段。'
)
a = _add_body(a,
    '最让我印象深刻的是阶段5——预训练数据校验。'
    '这个功能看似"多此一举"（数据在训练前已经准备好了，为什么要再查一遍？），'
    '但实际使用中确实帮我们拦住了很多隐蔽问题：标签框超出图像边界、'
    '训练集中某类别只有个位数样本、图像文件损坏……这些问题如果没有提前发现，'
    '会在训练中途才暴露，浪费宝贵的GPU时间。这个设计让我明白：'
    '一个好的系统应该"尽早失败"（fail fast），在问题造成的损失最小的阶段就暴露它。'
)
a = _add_body(a,
    '权重归档机制的命名规范也让我意识到规范化的价值——当你有几十个训练产物时，'
    '靠文件名就能快速找到目标模型，而不需要打开每个模型的配置文件逐一核对。'
)

a = _add_heading(a, '对 evaluation 模块的感悟')
a = _add_body(a,
    '设计评估子系统时，我最大的收获是学到了"与训练系统的同构设计"这一架构理念。'
    'ValService的代码结构与TrainService高度相似（都是八阶段流水线），'
    '但关键差异点（权重解析方向、不设archive、配置类不同）恰恰定义了评估的独特语义。'
    '这种"同构中见差异"的设计让我理解了DRY原则的真正含义——复用结构，但不抹杀差异。'
)
a = _add_body(a,
    'ValMetrics的数据结构设计也花了不少心思。'
    '从ultralytics的results对象中提取指标时，不同版本、不同任务类型的返回结构差异很大，'
    '需要做大量防御性处理（numpy scalar转float、缺失字段填NaN、从save_dir推断task类型……）。'
    '这种"外部API适配"的经验让我对现实工程中"脏数据"和"接口不一致"有了清醒的认识——'
    '教科书上的API总是干净的，现实中的API总有意想不到的坑。'
)
a = _add_body(a,
    '评估报告的CJK感知表格输出也让我对中文字符宽度计算有了新的认识。'
    'Python标准库的字符串宽度计算对CJK字符不准确，需要用专门的string_utils来处理，'
    '否则表格对齐在中文环境下会错乱。这种"看似简单实则复杂"的问题，正是工程实践中最需要耐心的部分。'
)

# ── 保存 ──
output = 'docs/姓名_学号_学生实训总结报告.docx'
doc.save(output)
print(f'OK: {output}')
