"""项目路径配置。

代码里原来把目录写死成 ``D:\\code\\...``，这样整个项目只能放在那个固定位置，
搬到另一台机器（比如老师办公室的电脑）上就得逐个文件改路径。
这里改成读一个配置文件，配置文件由 ``paths.local.json`` 提供，
读不到时退回本文件里的默认值。

配置项：

* ``project_root``：本项目根目录，即含本文件的上一级目录
* ``repos_root``：五个对比方法的源码仓库根目录
* ``envs_root``：五个 Python 虚拟环境的父目录
* ``base_python``：基础 Python 解释器（建虚拟环境时用）
* ``paper_root``：论文素材目录，含方法论与体例参考

在项目根目录下放一个 ``paths.local.json`` 即可覆盖，例如：

    {
      "repos_root": "D:/bcn-work/causal-discovery-repro",
      "envs_root": "D:/bcn-work/envs"
    }
"""

from __future__ import annotations

import json
import os
from typing import Dict

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = HERE

_DEFAULTS: Dict[str, str] = {
    "project_root": PROJECT_ROOT,
    "repos_root": r"D:\code\causal-discovery-repro",
    "envs_root": r"D:\code\envs",
    "base_python": r"D:\develop\Anaconda\python.exe",
    "paper_root": r"D:\论文\BCN",
}

CONFIG_NAME = "paths.local.json"


def _load() -> Dict[str, str]:
    values = dict(_DEFAULTS)
    path = os.path.join(PROJECT_ROOT, CONFIG_NAME)
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                values.update(json.load(f))
        except (OSError, ValueError) as exc:
            print(f"警告：读取 {CONFIG_NAME} 失败，用默认值：{exc}")
    return values


CONF = _load()

PROJECT_ROOT = CONF["project_root"]
REPOS_ROOT = CONF["repos_root"]
ENVS_ROOT = CONF["envs_root"]
BASE_PYTHON = CONF["base_python"]
PAPER_ROOT = CONF["paper_root"]


def env_python(name: str) -> str:
    """某个对比方法的虚拟环境解释器路径。"""
    return os.path.join(ENVS_ROOT, name, "Scripts", "python.exe")


def repo_path(*parts: str) -> str:
    """方法源码仓库里的某个路径。"""
    return os.path.join(REPOS_ROOT, *parts)


def paper_path(*parts: str) -> str:
    """论文素材目录里的某个路径。"""
    return os.path.join(PAPER_ROOT, *parts)


def describe() -> str:
    """把当前配置打印出来，便于排查路径问题。"""
    return "\n".join([
        f"项目根目录  {PROJECT_ROOT}",
        f"方法源码仓库 {REPOS_ROOT}",
        f"虚拟环境目录 {ENVS_ROOT}",
        f"基础解释器  {BASE_PYTHON}",
        f"论文素材    {PAPER_ROOT}",
    ])
