#!/usr/bin/env python
# @FileName  : labels.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : 英文类别 → 中文显示名映射
"""
类别名中英文映射。

数据来源:
    从 apps/platform/configs/datasets/*.yaml 提取全部类别名,
    建立英文 → 中文映射表。本模块不依赖宿主项目,可独立拷贝。

扩展方式:
    1. 直接往 _BUILTIN 字典加条目
    2. 调用 register() 批量注册
    3. 把自定义 YAML 放到 configs/datasets/ 下,启动时自动扫描
"""
from __future__ import annotations

from pathlib import Path

import yaml

# ══════════════════════════════════════════════════════════════
#  内置映射 — 从 configs/datasets/*.yaml 提取
# ══════════════════════════════════════════════════════════════

_BUILTIN: dict[str, str] = {
    # ── PKLot (车位检测) ──────────────────────────────────
    "space-empty":    "空车位",
    "space-occupied": "已占用",

    # ── plantdoc / toy_voc (植物病害) ─────────────────────
    "Potato leaf early blight":               "马铃薯早疫病",
    "grape leaf":                             "葡萄叶",
    "grape leaf black rot":                   "葡萄黑腐病",
    "Bell_pepper leaf":                       "甜椒叶",
    "Potato leaf":                            "马铃薯叶",
    "Peach leaf":                             "桃叶",
    "Tomato leaf":                            "番茄叶",
    "Corn leaf blight":                       "玉米叶枯病",
    "Apple Scab Leaf":                        "苹果疮痂病",
    "Bell_pepper leaf spot":                  "甜椒叶斑病",
    "Cherry leaf":                            "樱桃叶",
    "Tomato Early blight leaf":               "番茄早疫病",
    "Tomato leaf bacterial spot":             "番茄细菌性叶斑病",
    "Apple rust leaf":                        "苹果锈病",
    "Tomato leaf yellow virus":               "番茄黄化病毒",
    "Corn Gray leaf spot":                    "玉米灰斑病",
    "Corn rust leaf":                         "玉米锈病",
    "Tomato Septoria leaf spot":              "番茄斑枯病",
    "Raspberry leaf":                         "树莓叶",
    "Squash Powdery mildew leaf":             "南瓜白粉病",
    "Tomato mold leaf":                       "番茄霉病",
    "Strawberry leaf":                        "草莓叶",
    "Tomato leaf late blight":                "番茄晚疫病",
    "Potato leaf late blight":                "马铃薯晚疫病",
    "Tomato leaf mosaic virus":               "番茄花叶病毒",
    "Blueberry leaf":                         "蓝莓叶",
    "Apple leaf":                             "苹果叶",
    "Soyabean leaf":                          "大豆叶",
    "Tomato two spotted spider mites leaf":   "番茄二斑叶螨",
    "Soybean leaf":                           "黄豆叶",

    # ── COCO 常用类(预置,实际用时从数据集 YAML 加载) ─────
    "person":    "人",
    "bicycle":   "自行车",
    "car":       "车",
    "motorcycle": "摩托车",
    "airplane":  "飞机",
    "bus":       "公交车",
    "train":     "火车",
    "truck":     "卡车",
    "boat":      "船",
    "traffic light": "红绿灯",
    "fire hydrant":  "消防栓",
    "stop sign":     "停止牌",
    "parking meter": "停车计费器",
    "bench":     "长椅",
    "bird":      "鸟",
    "cat":       "猫",
    "dog":       "狗",
    "horse":     "马",
    "sheep":     "羊",
    "cow":       "牛",
    "elephant":  "大象",
    "bear":      "熊",
    "zebra":     "斑马",
    "giraffe":   "长颈鹿",
    "backpack":  "背包",
    "umbrella":  "雨伞",
    "handbag":   "手提包",
    "tie":       "领带",
    "suitcase":  "行李箱",
    "frisbee":   "飞盘",
    "skis":      "滑雪板",
    "snowboard": "滑雪单板",
    "sports ball": "球",
    "kite":      "风筝",
    "baseball bat": "棒球棒",
    "baseball glove": "棒球手套",
    "skateboard": "滑板",
    "surfboard":  "冲浪板",
    "tennis racket": "网球拍",
    "bottle":    "瓶子",
    "wine glass": "酒杯",
    "cup":       "杯子",
    "fork":      "叉子",
    "knife":     "刀",
    "spoon":     "勺子",
    "bowl":      "碗",
    "banana":    "香蕉",
    "apple":     "苹果",
    "sandwich":  "三明治",
    "orange":    "橘子",
    "broccoli":  "西兰花",
    "carrot":    "胡萝卜",
    "hot dog":   "热狗",
    "pizza":     "披萨",
    "donut":     "甜甜圈",
    "cake":      "蛋糕",
    "chair":     "椅子",
    "couch":     "沙发",
    "potted plant": "盆栽",
    "bed":       "床",
    "dining table": "餐桌",
    "toilet":    "马桶",
    "tv":        "电视",
    "laptop":    "笔记本",
    "mouse":     "鼠标",
    "remote":    "遥控器",
    "keyboard":  "键盘",
    "cell phone": "手机",
    "microwave": "微波炉",
    "oven":      "烤箱",
    "toaster":   "烤面包机",
    "sink":      "水槽",
    "refrigerator": "冰箱",
    "book":      "书",
    "clock":     "时钟",
    "vase":      "花瓶",
    "scissors":  "剪刀",
    "teddy bear": "泰迪熊",
    "hair drier": "吹风机",
    "toothbrush": "牙刷",
}

# 运行时注册的额外映射
_CUSTOM: dict[str, str] = {}


# ══════════════════════════════════════════════════════════════
#  公共 API
# ══════════════════════════════════════════════════════════════

def translate(name: str) -> str:
    """英文类别名 → 中文显示名。

    查找优先级: 自定义映射 > 内置映射 > 原样返回

    Args:
        name: 英文类别名(如 "space-empty")

    Returns:
        中文名(如 "空车位"),未找到时返回原名
    """
    if name in _CUSTOM:
        return _CUSTOM[name]
    return _BUILTIN.get(name, name)


def register(english: str, chinese: str) -> None:
    """注册一条中英文映射。"""
    _CUSTOM[english] = chinese


def register_batch(mapping: dict[str, str]) -> None:
    """批量注册映射。"""
    _CUSTOM.update(mapping)


def load_from_dataset_yaml(yaml_path: str | Path) -> dict[int, str]:
    """从数据集 YAML 中读取类别名列表。

    返回 {class_id: english_name} 字典。

    不直接修改映射表 —— 调用方拿到后自行决定哪些需要中文。
    """
    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names", {})
    return {int(k): v for k, v in names.items()}


def load_from_configs_dir(configs_dir: str | Path) -> dict[str, str]:
    """扫描 configs/datasets/ 下所有 YAML,返回汇总的英文 → 中文映射。

    YAML 中已有的类别用内置辞典翻译,没有翻译的保留英文原名。
    """
    configs_path = Path(configs_dir)
    all_names: set[str] = set()
    for yaml_file in configs_path.glob("*.yaml"):
        try:
            names = load_from_dataset_yaml(yaml_file)
            all_names.update(names.values())
        except Exception:
            continue

    result: dict[str, str] = {}
    for name in sorted(all_names):
        result[name] = translate(name)

    return result


def list_all() -> dict[str, str]:
    """返回全部已注册映射(含内置 + 自定义)。"""
    result = dict(_BUILTIN)
    result.update(_CUSTOM)
    return result
