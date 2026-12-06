#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :loaders.py
# @Time      :2026/6/11 11:09:54
# @Author    :雨霓同学
# @Project   :ODPlatform-stu
# @Function  :
from __future__ import annotations

import json
import logging
import os
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import yaml

logger = logging.getLogger(__name__)

# 工具函数
def _drop_none(d: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}

# YAMLLoader
class YAMLLoader:
    """
    加载YAML配置文件，并将其转换为字典
    """
    def __init__(self, config_dir: Optional[Union[str, Path]] = None):
        self.config_dir = Path(config_dir) if config_dir else None

    def load(self, filename:Union[str, Path]) -> Dict[str, Any]:
        """加载Yaml配置文件"""
        filepath = self._resolve_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"YAML文件不存在: {filepath}\n"
                                    f"请先生成默认的配置模板，odp-gen-config {filepath.stem}\n"
                                    f"生成后你可以编辑该文件并重新运行")
        # 读文件
        try:
            content = filepath.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            logger.warning(f"UTF-8解码失败，尝试使用系统默认编码: {filepath}")
            content = filepath.read_text()

        # 空文件处理
        if not content.strip():
            logger.debug(f"YAML文件为空: {filepath}")
            return {}

        # 解析YAML
        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError as e:
            logger.error(f"YAML解析失败: {filepath}")
            raise e
        # 顶层结构检查
        if data is None:
            return {}
        if not isinstance(data, dict):
            logger.error(f"YAML文件顶层结构错误: {filepath}")
            raise ValueError(f"YAML文件顶层结构错误: {filepath}")

        # 过滤掉None值
        return _drop_none(data)

    def _resolve_path(self, filename: Union[str, Path]) -> Path:
        """解析文件路径"""
        path = Path(filename)
        if path.is_absolute():
            return path
        if self.config_dir:
            return (self.config_dir / path).resolve()

        return path.resolve()

def _parse_env_value(value: str) -> Any:
    s = value.strip()
    if not s:
        return ""
    lower = s.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"null", "none"}:
        return None
    try:
        if lower.startswith("0") and len(lower) > 1 and lower[1].isdigit():
            raise ValueError
        return int(s)
    except Exception:
        pass
    try:
        return float(s)
    except Exception:
        pass
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except Exception:
            return s
    return s


class EnvLoader:
    def __init__(
        self,
        prefix: str = "ODP_",
        *,
        nested_delimiter: str = "__",
        environ: Optional[Mapping[str, str]] = None,
    ):
        self.prefix = prefix
        self.nested_delimiter = nested_delimiter
        self.environ = dict(environ) if environ is not None else os.environ

    def load(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for raw_key, raw_val in self.environ.items():
            if not raw_key.startswith(self.prefix):
                continue
            key = raw_key[len(self.prefix):]
            if not key:
                continue
            parts = [p for p in key.split(self.nested_delimiter) if p]
            if not parts:
                continue
            value = _parse_env_value(raw_val)
            cursor: Dict[str, Any] = result
            for p in parts[:-1]:
                current = cursor.get(p)
                if not isinstance(current, dict):
                    current = {}
                    cursor[p] = current
                cursor = current
            cursor[parts[-1]] = value
        return result


# CLILoader
class CLILoader:
    """
    从命令行参数中加载配置
    """
    # 默认排除掉控制字段，不应该进配置
    DEFAULT_EXCLUDE: set[str]= {
        "help", 'config', "cfg", "yaml_path", 'debug', 'version'
    }

    def __init__(self, exclude: Optional[List[str]] = None,
                mapping: Optional[Dict[str, str]] = None):
        self.exclude = self.DEFAULT_EXCLUDE | set(exclude or [])
        self.mapping = mapping or {}

    def load(self,args: Optional[Union[Namespace, Dict[str, Any]]] = None,
            filter_none: bool = True) -> Dict[str, Any]:
        if args is None:
            args = {}
        if isinstance(args, Namespace):
            raw = vars(args)
        elif isinstance(args, dict):
            raw = args
        else:
            raise TypeError(f"参数类型错误: {type(args)}")

        # 过滤 + 映射
        result: Dict[str, Any] = {}
        for key, value in raw.items():
            # 排除控制字段 + 私有字段
            if key in self.exclude or key.startswith("_"):
                continue
            if filter_none and value is None:
                continue

            # 参数名映射
            mapped_key = self.mapping.get(key, key)
            result[mapped_key] = value
        return result

# 便捷函数
def load_all_sources(
        yaml_path: Optional[Union[str, Path]] = None,
        yaml_dir: Optional[Union[str, Path]] = None,
        cli_args: Optional[Union[Namespace, Dict[str, Any]]] = None,
        cli_exclude: Optional[List[str]] = None,
        cli_mapping: Optional[Dict[str, str]] = None,
        env_prefix: Optional[str] = "ODP_",
        env_environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    yaml_config: Dict[str, Any] = {}
    if yaml_path:
        loader = YAMLLoader(config_dir=yaml_dir)
        yaml_config = loader.load(yaml_path)

    env_config: Dict[str, Any] = {}
    if env_prefix:
        env_loader = EnvLoader(prefix=env_prefix, environ=env_environ)
        env_config = env_loader.load()

    cli_loader = CLILoader(exclude=cli_exclude, mapping=cli_mapping)
    cli_config = cli_loader.load(cli_args)

    return {"yaml": yaml_config, "env": env_config, "cli": cli_config}