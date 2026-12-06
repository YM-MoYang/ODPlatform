/**
 * 任务配置（TaskProfile）模块.
 *
 * 每个 profile 定义一组推理预设：模型、阈值、中文标签映射。
 * 前端切换任务类型时，表单字段自动同步 profile 的默认值。
 *
 * 使用示例:
 *   import { TASK_PROFILES, getProfile, DEFAULT_PROFILE } from "./profiles.js";
 *   const p = getProfile("vehicle");
 *   console.log(p.model);  // "yolo26l.pt"
 */

// ── 车辆检测标签映射 ──
const VEHICLE_LABELS = {
  car: "汽车",
  bus: "公交车",
  truck: "卡车",
  motorcycle: "摩托车",
  bicycle: "自行车",
  tricycle: "三轮车",
  license_plate: "车牌",
  person: "行人",
  traffic_light: "红绿灯",
  traffic_sign: "交通标志",
};

// ── 通用检测标签映射（COCO 常用类） ──
const GENERAL_LABELS = {
  person: "人员",
  bicycle: "自行车",
  car: "汽车",
  motorcycle: "摩托车",
  airplane: "飞机",
  bus: "公交车",
  train: "火车",
  truck: "卡车",
  boat: "船",
  traffic_light: "红绿灯",
  fire_hydrant: "消防栓",
  stop_sign: "停止标志",
  parking_meter: "停车计费器",
  bench: "长椅",
  bird: "鸟",
  cat: "猫",
  dog: "狗",
  horse: "马",
  sheep: "羊",
  cow: "牛",
  elephant: "大象",
  bear: "熊",
  zebra: "斑马",
  giraffe: "长颈鹿",
  backpack: "背包",
  umbrella: "雨伞",
  handbag: "手提包",
  tie: "领带",
  suitcase: "行李箱",
  frisbee: "飞盘",
  skis: "滑雪板",
  snowboard: "单板",
  sports_ball: "球",
  kite: "风筝",
  baseball_bat: "棒球棒",
  baseball_glove: "棒球手套",
  skateboard: "滑板",
  surfboard: "冲浪板",
  tennis_racket: "网球拍",
  bottle: "瓶子",
  wine_glass: "酒杯",
  cup: "杯子",
  fork: "叉子",
  knife: "刀",
  spoon: "勺子",
  bowl: "碗",
  banana: "香蕉",
  apple: "苹果",
  sandwich: "三明治",
  orange: "橙子",
  broccoli: "西兰花",
  carrot: "胡萝卜",
  hot_dog: "热狗",
  pizza: "披萨",
  donut: "甜甜圈",
  cake: "蛋糕",
  chair: "椅子",
  couch: "沙发",
  potted_plant: "盆栽",
  bed: "床",
  dining_table: "餐桌",
  toilet: "马桶",
  tv: "电视",
  laptop: "笔记本",
  mouse: "鼠标",
  remote: "遥控器",
  keyboard: "键盘",
  cell_phone: "手机",
  microwave: "微波炉",
  oven: "烤箱",
  toaster: "烤面包机",
  sink: "水槽",
  refrigerator: "冰箱",
  book: "书",
  clock: "时钟",
  vase: "花瓶",
  scissors: "剪刀",
  teddy_bear: "泰迪熊",
  hair_drier: "吹风机",
  toothbrush: "牙刷",
};

/** @typedef {{ id: string, name: string, icon: string, model: string, conf: number, iou: number, labelMapping: Record<string,string> }} TaskProfile */

/** @type {TaskProfile[]} */
export const TASK_PROFILES = [
  {
    id: "vehicle",
    name: "车辆检测",
    icon: "🚗",
    model: "yolo26l.pt",
    conf: 0.05,
    iou: 0.45,
    labelMapping: VEHICLE_LABELS,
  },
  {
    id: "general",
    name: "通用检测",
    icon: "📦",
    model: "yolo26l.pt",
    conf: 0.25,
    iou: 0.45,
    labelMapping: GENERAL_LABELS,
  },
];

/** 默认任务类型 */
export const DEFAULT_PROFILE_ID = "vehicle";

/**
 * 按 id 查找任务配置.
 * @param {string} id
 * @returns {TaskProfile | undefined}
 */
export function getProfile(id) {
  return TASK_PROFILES.find((p) => p.id === id);
}

/**
 * 获取兜底配置（id 不存在时回退到第一个）.
 * @param {string} id
 * @returns {TaskProfile}
 */
export function getProfileOrFirst(id) {
  return getProfile(id) ?? TASK_PROFILES[0];
}
