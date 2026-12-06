#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :performance_utils.py
# @Time      :2026/6/7 16:17:00
# @Author    :雨霓同学
# @Project   :ODPlatform
# @Function  :
import time
import functools
from typing import Optional, Callable, Any


def _format_time_auto_unit(seconds: float) -> str:
    """将以秒为单位的时间自动转换为最合适的单位并格式化为字符串。

    根据时长大小自动选择单位:纳秒(ns)、微秒(μs)、毫秒(ms)、
    秒(s)、分(min)、时(h),让输出结果更直观易读。

    参数:
        seconds: 以秒为单位的时间(浮点数)。

    返回:
        带单位的格式化字符串,例如 "2.345 ms"、"1 min 30.500 s"。
    """
    # 负数兜底(理论上不会出现,防御性处理)
    if seconds < 0:
        return f"{seconds:.3f} s"

    if seconds < 1e-6:                       # < 1 微秒  → 纳秒
        return f"{seconds * 1e9:.3f} ns"
    elif seconds < 1e-3:                     # < 1 毫秒  → 微秒
        return f"{seconds * 1e6:.3f} μs"
    elif seconds < 1:                        # < 1 秒    → 毫秒
        return f"{seconds * 1e3:.3f} ms"
    elif seconds < 60:                       # < 1 分    → 秒
        return f"{seconds:.3f} s"
    elif seconds < 3600:                     # < 1 时    → 分 + 秒
        minutes, secs = divmod(seconds, 60)
        return f"{int(minutes)} min {secs:.3f} s"
    else:                                    # ≥ 1 时    → 时 + 分 + 秒
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{int(hours)} h {int(minutes)} min {secs:.3f} s"


def time_it(
    logger_instance: Optional[Any] = None,
    name: Optional[str] = None,
    iterations: int = 1,
) -> Callable:
    """记录被装饰函数执行时间的装饰器(工厂)。

    参数:
        logger_instance: 日志实例(需具备 .info 方法)。为 None 时退回到 print。
        name: 在日志中显示的名称。为 None 时使用被装饰函数的 __name__。
        iterations: 执行次数。大于 1 时连续执行多次,并额外报告平均耗时。

    返回:
        装饰器。被装饰函数的返回值保持不变(返回最后一次执行的结果),
        计时信息通过日志输出而非占用返回值。

    用法:
        @timer(logger_instance=log, name="任务A", iterations=100)
        def task(): ...
    """
    if iterations < 1:
        raise ValueError("iterations 必须 >= 1")

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            display_name = name if name is not None else func.__name__

            result = None
            # perf_counter 是测量耗时最精确的计时器,返回浮点秒
            start = time.perf_counter()
            for _ in range(iterations):
                result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start

            if iterations > 1:
                average = elapsed / iterations
                message = (
                    f"[{display_name}] 执行 {iterations} 次 | "
                    f"总耗时 {_format_time_auto_unit(elapsed)} | "
                    f"平均 {_format_time_auto_unit(average)}/次"
                )
            else:
                message = f"[{display_name}] 执行 {iterations} 次 | 耗时 {_format_time_auto_unit(elapsed)}"

            if logger_instance is not None:
                logger_instance.info(message)
            else:
                print(message)

            return result

        return wrapper

    return decorator


if __name__ == "__main__":
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    log = logging.getLogger("perf")

    # 示例 1:单次执行 + 使用 logger
    @time_it(logger_instance=log, name="快速求和")
    def quick():
        return sum(range(10_000))

    # 示例 2:多次执行 + 报告平均耗时
    @time_it(logger_instance=log, name="平方列表", iterations=10_000)
    def small_task():
        return [i * i for i in range(100)]

    # 示例 3:不传 logger,直接 print
    @time_it(name="睡眠测试")
    def slow():
        time.sleep(0.05)

    quick()
    small_task()
    slow()

    # 单独验证格式化函数在各量级下的输出
    print("\n--- _format_time_auto_unit 各量级演示 ---")
    for s in [3.2e-9, 2.5e-6, 4.7e-3, 3.14, 95.0, 3725.4]:
        print(f"{s:>12.2e} s  ->  {_format_time_auto_unit(s)}")
