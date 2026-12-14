"""在新机器上重建五个对比方法的 Python 环境。

这一步必须在每个环境的解释器里做，因为三个环境带有指向源码目录的可编辑安装
（dodiscover、CausalDisco、NPEET），它们的路径写死在解释器里，
把整个环境目录拷到新机器会直接失效。

路径从项目根目录的 paths.local.json 读（见 paths.py），
所以这个脚本跟着项目放在哪，就在哪建环境。

用法：

    python deploy/setup_envs.py

装完之后自检：

    python deploy/setup_envs.py --check
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from paths import BASE_PYTHON, ENVS_ROOT, REPOS_ROOT  # noqa: E402

# 每个环境的依赖清单，以及需要在本地安装的包。
# losam 的三个可编辑安装分别对应仓库里的 dodiscover、causaldisco_pkg、npeet_pkg，
# 另有 fcit 以 wheel 形式给出。
ENV_SPECS = {
    "lges": {
        "requirements": "requirements-lges.txt",
        "local": [],
    },
    "losam": {
        "requirements": "requirements-losam.txt",
        "local": [
            (os.path.join(REPOS_ROOT, "dodiscover"), "dodiscover"),
            (os.path.join(REPOS_ROOT, "causaldisco_pkg"), "CausalDisco"),
            (os.path.join(REPOS_ROOT, "npeet_pkg"), "NPEET"),
            (os.path.join(REPOS_ROOT, "fcit-1.2.0-py3-none-any.whl"), "fcit"),
        ],
    },
    "sdcd": {
        "requirements": "requirements-sdcd.txt",
        "local": [],
    },
    "dicola": {
        "requirements": "requirements-dicola.txt",
        "local": [],
    },
    "hybrid": {
        "requirements": "requirements-hybrid.txt",
        "local": [],
    },
}

# 每个环境跑完自检时要能导入的模块，用来确认环境不是建起来了但是缺东西。
CHECK_IMPORTS = {
    "lges": ["numpy", "scipy", "sklearn", "pandas", "torch"],
    "losam": ["numpy", "scipy", "sklearn", "pandas", "dodiscover.toporder"],
    "sdcd": ["numpy", "scipy", "sklearn", "pandas", "igraph"],
    "dicola": ["numpy", "scipy", "sklearn", "pandas"],
    "hybrid": ["numpy", "scipy", "sklearn", "pandas"],
}

# 方法源码仓库里必须存在的目录，源码要跟着代码一起搬到新机器。
REPO_DIRS = ["dodiscover", "causaldisco_pkg", "npeet_pkg", "lges", "losam",
              "sdcd", "dicola", "hybrid-discovery", "mywork"]


def run(cmd: list, cwd: str = None) -> int:
    print("  $", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
    return proc.returncode


def base_python() -> str:
    """找基础解释器。新机器上先装一个 Python 3.12。"""
    cands = [BASE_PYTHON, r"C:\ProgramData\Anaconda3\python.exe",
             r"D:\develop\Anaconda\python.exe", sys.executable]
    for cand in cands:
        if cand and os.path.exists(cand):
            return cand
    return sys.executable


def make_env(name: str, python: str) -> bool:
    env_dir = os.path.join(ENVS_ROOT, name)
    if os.path.exists(os.path.join(env_dir, "Scripts", "python.exe")):
        print(f"[{name}] 环境已存在，跳过创建", flush=True)
        return True
    os.makedirs(ENVS_ROOT, exist_ok=True)
    print(f"[{name}] 创建虚拟环境", flush=True)
    if run([python, "-m", "venv", env_dir]) != 0:
        print(f"[{name}] 创建失败", flush=True)
        return False
    return True


def install_deps(name: str) -> bool:
    spec = ENV_SPECS[name]
    req = os.path.join(HERE, spec["requirements"])
    exe = os.path.join(ENVS_ROOT, name, "Scripts", "python.exe")
    ok = True

    print(f"[{name}] 升级 pip", flush=True)
    run([exe, "-m", "pip", "install", "--upgrade", "pip", "wheel"])

    print(f"[{name}] 安装依赖清单", flush=True)
    # 可编辑安装的包不在 PyPI 上，先把它们从清单里去掉，
    # 因为它们要在源码目录就位之后单独装。
    tmp = os.path.join(HERE, f"_req_{name}.txt")
    with open(req, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    keep = []
    for ln in lines:
        low = ln.lower()
        if low.startswith("-e ") or low.startswith("#") or "@ file://" in low:
            continue
        if ln.strip() == "":
            continue
        keep.append(ln)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(keep) + "\n")
    if keep:
        if run([exe, "-m", "pip", "install", "-r", tmp]) != 0:
            ok = False
    os.remove(tmp)

    for path, label in spec["local"]:
        if not os.path.exists(path):
            print(f"[{name}] 本地包缺失，跳过：{path}", flush=True)
            ok = False
            continue
        print(f"[{name}] 安装本地包 {label}", flush=True)
        if run([exe, "-m", "pip", "install", "-e", path]) != 0:
            ok = False
    return ok


def check_env(name: str) -> bool:
    exe = os.path.join(ENVS_ROOT, name, "Scripts", "python.exe")
    if not os.path.exists(exe):
        print(f"[{name}] 解释器不存在", flush=True)
        return False
    code = "import " + ", ".join(CHECK_IMPORTS[name]) + "; print('ok')"
    proc = subprocess.run([exe, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[{name}] 自检失败：{proc.stderr.strip()[-300:]}", flush=True)
        return False
    print(f"[{name}] 自检通过", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="只做自检，不安装")
    parser.add_argument("--envs", default=",".join(ENV_SPECS),
                        help="要处理的环境名，逗号分隔")
    args = parser.parse_args()

    names = [n.strip() for n in args.envs.split(",") if n.strip()]

    if not args.check:
        python = base_python()
        print(f"基础解释器：{python}", flush=True)
        print(f"项目根目录：{os.path.dirname(HERE)}", flush=True)
        print(f"方法源码仓库：{REPOS_ROOT}", flush=True)
        print(f"虚拟环境目录：{ENVS_ROOT}", flush=True)
        missing = [d for d in REPO_DIRS
                   if not os.path.isdir(os.path.join(REPOS_ROOT, d))]
        if missing:
            print("警告：以下仓库目录不存在，请先复制过来：" + ", ".join(missing))
        for name in names:
            print(f"\n===== {name} =====", flush=True)
            if make_env(name, python):
                install_deps(name)

    print("\n===== 自检 =====", flush=True)
    all_ok = True
    for name in names:
        all_ok &= check_env(name)
    print("\n全部通过" if all_ok else "\n存在未通过的环境")


if __name__ == "__main__":
    main()
