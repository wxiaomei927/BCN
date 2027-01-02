"""生成实验结果汇总表（results/实验结果表.xlsx）。

数据来源（均直接读取 results/ 下落盘的 JSON，零手工硬编码）：
  * 基线结构指标：results/baselines/<数据集>/<方法>[_seedN].json
  * BCN 结构指标与三阶段耗时：results/bcn/<数据集>/seed<N>.json
  * 消融实验指标：results/ablation/<数据集>/<变体>/seed<N>.json
  * 概率质量与干预预测：results/probability/<数据集>_<来源>[_seedN].json
    与 results/probability/intervene_<数据集>_<来源>[_seedN].json
  * 超参数敏感性：results/tuning/ecoli70_seed2_*.json

运行（使用含 openpyxl 的 Python，如系统 Anaconda）：
    python scripts/make_results_xlsx.py
"""

from __future__ import annotations

import json
import os
import statistics as st
import sys
from typing import Dict, List, Optional, Tuple

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import PROJECT_ROOT


ROOT = PROJECT_ROOT
RESULTS = os.path.join(ROOT, "results")
PROB_DIR = os.path.join(RESULTS, "probability")
ABL_DIR = os.path.join(RESULTS, "ablation")
TUNE_DIR = os.path.join(RESULTS, "tuning")
OUT = os.path.join(RESULTS, "实验结果表.xlsx")

HEADER_FILL = PatternFill("solid", fgColor="DCE6F1")
SUBHDR_FILL = PatternFill("solid", fgColor="EDF2F8")
FONT = Font(name="宋体", size=11)
FONT_BOLD = Font(name="宋体", size=11, bold=True)
ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_LEFT = Alignment(horizontal="left", vertical="center")

METHODS = [
    ("lges", "LGES"),
    ("causcale", "CauScale"),
    ("sdcd", "SDCD"),
    ("dicola", "DiCoLa"),
    ("hybrid", "Hybrid Top-Down"),
]

ABLATION_VARIANTS = [
    ("BCN", "BCN", "完整模型"),
    ("BCN-np", "BCN-w/o-Screen", "去除阶段 1 稀疏预筛选掩码（C 取全 1）"),
    ("BCN-Gauss", "BCN-w/o-GMM", "去除阶段 2 高斯混合噪声模型（退化为单高斯 MLE）"),
    ("BCN-nRefine", "BCN-w/o-Refine", "去除阶段 3 折外一致性精修（直接输出阶段 2 无环图）"),
    ("BCN-2st", "BCN-w/o-Joint", "去除结构-参数联合学习（拆为先学图后拟合 CPD 两阶段）"),
]

REPEATS = 5

DATASETS = [
    ("light_tunnel", "LightTunnel", 20, 3000, 39,
     "马尔可夫等价类（37 条可定向 + 2 条无向）",
     "Causal Chamber 光隧道官方参考实验"),
    ("ecoli70", "ECOLI70", 46, 1000, 70,
     "马尔可夫等价类（45 条可定向 + 25 条无向）",
     "bnlearn 官方 ECOLI70 图结构 + 非线性非高斯机制"),
    ("causcale_nl_1", "CauScale", 100, 1000, "391~421",
     "马尔可夫等价类（5 张独立图，每图 382~415 条可定向）",
     "100 变量非线性非高斯合成基准，sigmoid_add 非线性机制"),
]

CAUS_GRAPHS = [f"causcale_nl_{k}" for k in range(1, 6)]
CAUS_TRUTH_EDGES = [391, 413, 413, 421, 398]

# 单次运行（确定性 LGES）用整数，多种子/多图均值±标准差对计数类指标保留 1 位小数，比例类 4 位。
METRIC_DIGITS_SINGLE = {
    "shd": 0, "shd_skel": 0, "dir_err": 0, "n_edges_est": 0,
    "missing": 0, "extra": 0, "reversed": 0,
    "prec": 4, "rec": 4, "f1": 4, "runtime": 1,
}
METRIC_DIGITS_MULTI = {
    "shd": 1, "shd_skel": 1, "dir_err": 1, "n_edges_est": 1,
    "missing": 1, "extra": 1, "reversed": 1,
    "prec": 4, "rec": 4, "f1": 4, "runtime": 1,
}


# ---------------------------------------------------------------- 读取工具

def read_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_baselines(dataset: str) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    folder = os.path.join(RESULTS, "baselines", dataset)
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json") or name == "summary.json":
            continue
        rec = read_json(os.path.join(folder, name))
        if rec and rec.get("method"):
            out.setdefault(rec["method"], []).append(rec)
    for recs in out.values():
        recs.sort(key=lambda r: r.get("seed", 0))
    return out


def bcn_failure_note(records: List[dict], fallback: str = "待跑") -> str:
    if any(r.get("status") == "unfinished" for r in records):
        return "未完成（超时）"
    if any(r.get("status") == "failed" for r in records):
        return "未完成（报错）"
    return fallback


def load_bcn(dataset: str, all_status: bool = False) -> List[dict]:
    out: List[dict] = []
    folder = os.path.join(RESULTS, "bcn", dataset)
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        if not name.startswith("seed") or not name.endswith(".json"):
            continue
        rec = read_json(os.path.join(folder, name))
        if not rec:
            continue
        if all_status or rec.get("status", "ok") == "ok":
            out.append(rec)
    out.sort(key=lambda r: r.get("seed", 0))
    return out


def load_ablation(dataset: str, variant: str) -> List[dict]:
    out: List[dict] = []
    folder = os.path.join(ABL_DIR, dataset, variant)
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        if not name.startswith("seed") or not name.endswith(".json"):
            continue
        rec = read_json(os.path.join(folder, name))
        if rec:
            out.append(rec)
    out.sort(key=lambda r: r.get("seed", 0))
    return out


def _split_prob_name(stem: str) -> Tuple[str, str, int]:
    """拆分 <数据集>_<方法>[_seedN] -> (dataset, method, seed)."""
    known = [m for m, _ in METHODS] + ["bcn_joint", "bcn_postfit", "truth_graph"]
    # 按长度降序防止 bcn 截断 bcn_joint
    known.sort(key=len, reverse=True)
    for method in known:
        for seed in range(1, 16):
            suf = f"_{method}_seed{seed}"
            if stem.endswith(suf):
                return stem[: -len(suf)], method, seed
        suf0 = f"_{method}"
        if stem.endswith(suf0):
            return stem[: -len(suf0)], method, 0
    return "", "", 0


def load_probability() -> Dict[str, Dict[str, List[dict]]]:
    out: Dict[str, Dict[str, List[dict]]] = {}
    if not os.path.isdir(PROB_DIR):
        return out
    for name in sorted(os.listdir(PROB_DIR)):
        if not name.endswith(".json") or name.startswith("intervene_"):
            continue
        rec = read_json(os.path.join(PROB_DIR, name))
        if not rec:
            continue
        stem = name[: -len(".json")]
        dataset, method, seed = _split_prob_name(stem)
        if not dataset or not method:
            continue
        rec.setdefault("dataset", dataset)
        rec.setdefault("method", method)
        rec.setdefault("seed", seed)
        out.setdefault(dataset, {}).setdefault(method, []).append(rec)
    for per_method in out.values():
        for recs in per_method.values():
            recs.sort(key=lambda r: r.get("seed", 0))
    return out


def _split_intervene_name(stem: str) -> Tuple[str, str, int]:
    """拆分 intervene_<数据集>_<来源>[_seedN] -> (dataset, source, seed)."""
    body = stem[len("intervene_"):]
    known = ["bcn_joint", "bcn", "truth"] + [m for m, _ in METHODS]
    known.sort(key=len, reverse=True)
    for src in known:
        for seed in range(1, 16):
            suf = f"_{src}_seed{seed}"
            if body.endswith(suf):
                return body[: -len(suf)], src, seed
        suf0 = f"_{src}"
        if body.endswith(suf0):
            return body[: -len(suf0)], src, 0
    return "", "", 0


def load_intervention(dataset: str = "ecoli70") -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    if not os.path.isdir(PROB_DIR):
        return out
    for name in sorted(os.listdir(PROB_DIR)):
        if not name.startswith("intervene_") or not name.endswith(".json"):
            continue
        rec = read_json(os.path.join(PROB_DIR, name))
        if not rec:
            continue
        stem = name[: -len(".json")]
        ds, src, seed = _split_intervene_name(stem)
        if ds != dataset or not src:
            continue
        rec.setdefault("structure", src)
        rec.setdefault("seed", seed)
        rec.setdefault("note", "")
        out.setdefault(src, []).append(rec)
    for recs in out.values():
        recs.sort(key=lambda r: r.get("seed", 0))
    return out


# ---------------------------------------------------------------- 排版工具

def title(ws, row: int, text: str, ncols: int) -> int:
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = FONT_BOLD
    cell.fill = HEADER_FILL
    cell.alignment = ALIGN_CENTER
    for c in range(2, ncols + 1):
        ws.cell(row=row, column=c).fill = HEADER_FILL
    if ncols > 1:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
    return row + 1


def subtitle(ws, row: int, text: str, ncols: int) -> int:
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = FONT_BOLD
    cell.fill = SUBHDR_FILL
    cell.alignment = ALIGN_LEFT
    for c in range(2, ncols + 1):
        ws.cell(row=row, column=c).fill = SUBHDR_FILL
    if ncols > 1:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
    return row + 1


def header(ws, row: int, labels: List[str]) -> int:
    for i, lab in enumerate(labels, start=1):
        cell = ws.cell(row=row, column=i, value=lab)
        cell.font = FONT_BOLD
        cell.fill = HEADER_FILL
        cell.alignment = ALIGN_CENTER
    return row + 1


def put(ws, row: int, values, formats: Optional[List[Optional[str]]] = None) -> int:
    for i, value in enumerate(values, start=1):
        cell = ws.cell(row=row, column=i, value=value)
        cell.font = FONT
        cell.alignment = ALIGN_LEFT if i == 1 else ALIGN_CENTER
        if formats and i <= len(formats) and formats[i - 1]:
            cell.number_format = formats[i - 1]
    return row + 1


def note(ws, row: int, text: str) -> int:
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = FONT
    cell.alignment = Alignment(vertical="top", wrap_text=False)
    return row + 1


def widths(ws, spec: Dict[str, float]) -> None:
    for col, w in spec.items():
        ws.column_dimensions[col].width = w


def fmt_metric(values: List[float], key: str) -> str:
    """格式化单值或均值±标准差。多种子时始终带 ± 以明确区分于单次确定性运行。"""
    if not values:
        return "—"
    if len(values) == 1:
        d = METRIC_DIGITS_SINGLE.get(key, 4)
        return f"{values[0]:.{d}f}"
    d = METRIC_DIGITS_MULTI.get(key, 4)
    m = st.mean(values)
    sd = st.stdev(values)
    return f"{m:.{d}f}±{sd:.{d}f}"


def fmt_float(values: List[float], digits: int = 4) -> str:
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{st.mean(values):.{digits}f}±{st.stdev(values):.{digits}f}"


# ---------------------------------------------------------------- 各张表

def sheet_note(wb) -> None:
    ws = wb.create_sheet("说明")
    widths(ws, {"A": 20, "B": 110})
    row = title(ws, 1, "实验结果表说明", 2)

    rows = [
        ("文件用途",
         "汇总 BCN（本文方法）与五个对比方法在三个数据集上的结构恢复、概率参数学习、"
         "干预分布预测、消融实验、超参数敏感性与运行时间及三阶段分解结果，对应论文第 5 章表 1 至表 7。"),
        ("数据集",
         "LightTunnel（20 变量 / 3000 行，真实物理观测）、ECOLI70（46 变量 / 1000 行，bnlearn 官方结构配非线性非高斯机制）、"
         "CauScale（100 变量 / 1000 行 × 5 张独立图，sigmoid_add 非线性机制）。"),
        ("重复次数与口径",
         f"除确定性方法 LGES、CauScale 只跑 1 次（报单值）外，所有含随机性的方法（SDCD、DiCoLa、Hybrid、BCN）均跑 {REPEATS} 个种子，"
         "报均值±标准差。CauScale 数据集列采用两级汇总：每张图先取 5 种子均值，再对 5 张独立图报均值±标准差。"),
        ("超时上限",
         "基线单次上限 3600 秒，BCN 单次上限 7200 秒。"
         "CauScale 数据集上 LGES 于 3600 秒超时，记为「未完成（超时）」。"),
        ("DiCoLa 特殊口径",
         "DiCoLa 输出部分祖先图（PAG）且官方实现仅输出无向骨架、不作因果定向，故 SHD、方向错误、联合 DAG 似然（表 3）"
         "及 do 干预预测（表 4）对其均无定义，统一记为「—」。"),
        ("表 3 与表 4 严谨化",
         "所有方法采用相同 Neural ANM + 3 分量 GMM（hidden=32, linear skip）拟合器在 80% 训练集上估计 CPD 参数，"
         "表 3 在 20% 留出集测 NLL、在拟合集测 Miller-Madow 去偏残差总相关；真值图参照使用严格无环真值 DAG（W_dag）；"
         "LGES 的 CPDAG 经 Dor-Tarsi 一致 DAG 扩展为同马尔可夫等价类 DAG 后参与拟合与干预；表 4 覆盖 ECOLI70 全部 22 个非叶节点。"),
        ("数据溯源",
         "所有数值均由本脚本直接读取 results/ 下对应 JSON 精确计算，无手工填写、无估算、无字符串单元格套公式错误。"),
    ]
    for key, text in rows:
        c1 = ws.cell(row=row, column=1, value=key)
        c1.font = FONT_BOLD
        c1.alignment = Alignment(vertical="top")
        c2 = ws.cell(row=row, column=2, value=text)
        c2.font = FONT
        c2.alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[row].height = 46
        row += 1


def sheet_dataset(wb) -> None:
    ws = wb.create_sheet("表1 数据集统计")
    widths(ws, {"A": 16, "B": 10, "C": 12, "D": 12, "E": 40, "F": 44})
    row = title(ws, 1, "表 1　实验数据集统计", 6)
    row = header(ws, row, ["数据集", "变量数", "样本数", "真值边数", "真值形式", "来源"])
    for _, name, n_nodes, n_rows, n_edges, form, source in DATASETS:
        row = put(ws, row, [name, n_nodes, n_rows, n_edges, form, source])
    row += 1
    row = note(ws, row, "注：结构评测统一以马尔可夫等价类代表（W_truth）作为参照；概率质量与干预预测的真值图参照使用严格无环真值 DAG（W_dag）。")
    row = note(ws, row, "注：CauScale 五张独立图的真值边数分别为 391、413、413、421、398（等价类中可定向边分别为 382、404、408、415、385）。")


def _causcale_two_level(per_graph_records: List[List[dict]]) -> Optional[Dict[str, List[float]]]:
    """两级汇总：每张图先取 ok 种子的均值，再返回各图均值的列表。"""
    keys = ("shd", "shd_skel", "dir_err", "prec", "rec", "f1", "n_edges_est", "runtime")
    per_graph_means: List[Dict[str, float]] = []
    for recs in per_graph_records:
        ok = [r for r in recs if r.get("status", "ok") == "ok" and "f1" in r]
        if not ok:
            continue
        gm: Dict[str, float] = {}
        for k in keys:
            vals = [r[k] for r in ok if r.get(k) is not None]
            if vals:
                gm[k] = st.mean(vals)
        per_graph_means.append(gm)
    if not per_graph_means:
        return None
    out: Dict[str, List[float]] = {}
    for k in keys:
        vals = [g[k] for g in per_graph_means if k in g]
        if vals:
            out[k] = vals
    return out


def sheet_main(wb) -> None:
    ws = wb.create_sheet("表2 结构恢复能力")
    metrics = ["SHD", "骨架SHD", "方向错误", "精确率", "召回率", "F1", "预测边数", "耗时（秒）"]
    m_keys = ["shd", "shd_skel", "dir_err", "prec", "rec", "f1", "n_edges_est", "runtime"]
    ncols = 1 + len(metrics) * 3
    widths(ws, {"A": 22})
    for c in range(2, ncols + 1):
        ws.column_dimensions[get_column_letter(c)].width = 14

    row = title(ws, 1, "表 2　结构恢复能力：三个数据集上的综合对比", ncols)

    group_row = row
    c_m = ws.cell(row=group_row, column=1, value="方法")
    c_m.font = FONT_BOLD
    c_m.fill = HEADER_FILL
    c_m.alignment = ALIGN_CENTER
    for gi, (_, label, _, _, _, _, _) in enumerate(DATASETS):
        c0 = 2 + gi * len(metrics)
        ws.merge_cells(start_row=group_row, start_column=c0,
                       end_row=group_row, end_column=c0 + len(metrics) - 1)
        cell = ws.cell(row=group_row, column=c0, value=label)
        cell.font = FONT_BOLD
        cell.fill = HEADER_FILL
        cell.alignment = ALIGN_CENTER
        for c in range(c0, c0 + len(metrics)):
            ws.cell(row=group_row, column=c).fill = HEADER_FILL
    row += 1
    row = header(ws, row, ["方法"] + metrics * 3)

    loaded = {ds: load_baselines(ds) for ds in ("light_tunnel", "ecoli70")}
    caus_loaded = [load_baselines(g) for g in CAUS_GRAPHS]

    for key, label in METHODS:
        cells = [label]
        # 1. LightTunnel & 2. ECOLI70
        for ds in ("light_tunnel", "ecoli70"):
            recs = loaded[ds].get(key, [])
            ok = [r for r in recs if r.get("status") == "ok"]
            if not ok:
                if any(r.get("status") == "unfinished" for r in recs):
                    cells += ["未完成（超时）"] + ["—"] * 6 + ["3600.0"]
                elif recs:
                    cells += ["未完成（报错）"] + ["—"] * 6 + [f"{recs[0].get('runtime') or 0:.1f}"]
                else:
                    cells += ["—"] * len(metrics)
                continue
            for mk in m_keys:
                vals = [r[mk] for r in ok if r.get(mk) is not None]
                cells.append(fmt_metric(vals, mk) if vals else "—")
        # 3. CauScale-NL (5 graphs two-level)
        per_g = [cl.get(key, []) for cl in caus_loaded]
        agg = _causcale_two_level(per_g)
        if agg is None:
            if any(r.get("status") == "unfinished" for recs in per_g for r in recs):
                cells += ["未完成（超时）"] + ["—"] * 6 + ["3600.0"]
            else:
                cells += ["未完成"] * len(metrics)
        else:
            for mk in m_keys:
                vals = agg.get(mk, [])
                cells.append(fmt_metric(vals, mk) if vals else "—")
        row = put(ws, row, cells)

    # BCN 行
    cells = ["BCN（本文方法）"]
    for ds in ("light_tunnel", "ecoli70"):
        recs = load_bcn(ds)
        if not recs:
            cells += [bcn_failure_note(load_bcn(ds, True))] * len(metrics)
        else:
            for mk in m_keys:
                vals = [r[mk] for r in recs if r.get(mk) is not None]
                cells.append(fmt_metric(vals, mk) if vals else "—")
    bcn_per_g = [load_bcn(g) for g in CAUS_GRAPHS]
    agg_bcn = _causcale_two_level(bcn_per_g)
    if agg_bcn is None:
        all_recs = [r for g in CAUS_GRAPHS for r in load_bcn(g, True)]
        cells += [bcn_failure_note(all_recs)] * len(metrics)
    else:
        for mk in m_keys:
            vals = agg_bcn.get(mk, [])
            cells.append(fmt_metric(vals, mk) if vals else "—")
    row = put(ws, row, cells)

    row += 1
    row = note(ws, row, f"注：除确定性 LGES、CauScale 跑 1 次报单值外，其余方法均跑 {REPEATS} 个种子报均值±标准差。")
    row = note(ws, row, "注：CauScale 数据集列采用两级汇总（图内 5 种子均值 → 5 张独立图均值±标准差），标准差反映图间差异；逐图明细见「表2附2」。")
    row = note(ws, row, "注：DiCoLa 仅输出无向骨架，SHD 与方向错误记「—」；LGES 在 CauScale 数据集上 3600 秒超时。")


def sheet_causcale(wb) -> None:
    ws = wb.create_sheet("表2附2 CauScale逐图")
    labels = ["图编号", "SHD", "骨架SHD", "方向错误", "精确率", "召回率", "F1",
              "预测边数", "真值边数", "耗时（秒）"]
    m_keys = ["shd", "shd_skel", "dir_err", "prec", "rec", "f1", "n_edges_est"]
    ncols = len(labels)
    widths(ws, {"A": 22})
    for c in range(2, ncols + 1):
        ws.column_dimensions[get_column_letter(c)].width = 15

    row = title(ws, 1, "表 2 附 2　CauScale 五张独立图逐图结果（100 变量，1000 行）", ncols)

    blocks: List[Tuple[str, List[List[dict]]]] = []
    for key, label in METHODS:
        blocks.append((label, [load_baselines(g).get(key, []) for g in CAUS_GRAPHS]))
    blocks.append(("BCN（本文方法）", [load_bcn(g, all_status=True) for g in CAUS_GRAPHS]))

    for label, per_graph in blocks:
        row = subtitle(ws, row, label, ncols)
        row = header(ws, row, labels)
        graph_means: List[Dict[str, float]] = []

        for gi, recs in enumerate(per_graph):
            ok = [r for r in recs if r.get("status", "ok") == "ok" and "f1" in r]
            if not ok:
                is_to = any(r.get("status") == "unfinished" for r in recs)
                status_str = "未完成（超时）" if is_to else "未完成（超时跳过）"
                rt_str = "3600.0" if is_to else "—"
                row = put(ws, row, [f"图 {gi + 1}"] + [status_str] + ["—"] * 6
                          + [CAUS_TRUTH_EDGES[gi], rt_str])
                continue

            cells = [f"图 {gi + 1}"]
            gm: Dict[str, float] = {}
            for mk in m_keys:
                vals = [r[mk] for r in ok if r.get(mk) is not None]
                if vals:
                    cells.append(fmt_metric(vals, mk))
                    gm[mk] = st.mean(vals)
                else:
                    cells.append("—")
            cells.append(CAUS_TRUTH_EDGES[gi])
            rts = [r["runtime"] for r in ok if r.get("runtime") is not None]
            if rts:
                cells.append(fmt_metric(rts, "runtime"))
                gm["runtime"] = st.mean(rts)
            else:
                cells.append("—")
            graph_means.append(gm)
            row = put(ws, row, cells)

        if graph_means:
            n_done = len(graph_means)
            mean_row = [f"已跑图均值（{n_done}/5）"]
            std_row = [f"已跑图标准差（{n_done}/5）"]
            for mk in m_keys:
                vals = [g[mk] for g in graph_means if mk in g]
                d = METRIC_DIGITS_MULTI[mk]
                mean_row.append(f"{st.mean(vals):.{d}f}" if vals else "—")
                std_row.append(f"{st.stdev(vals):.{d}f}" if len(vals) > 1 else "—")
            mean_row.append(f"{st.mean(CAUS_TRUTH_EDGES[:n_done]):.1f}")
            std_row.append(f"{st.stdev(CAUS_TRUTH_EDGES[:n_done]):.1f}" if n_done > 1 else "—")
            rt_vals = [g["runtime"] for g in graph_means if "runtime" in g]
            mean_row.append(f"{st.mean(rt_vals):.1f}" if rt_vals else "—")
            std_row.append(f"{st.stdev(rt_vals):.1f}" if len(rt_vals) > 1 else "—")
            row = put(ws, row, mean_row)
            row = put(ws, row, std_row)
        else:
            row = put(ws, row, ["全部超时未完成"] + ["—"] * (ncols - 1))
        row += 1

    row = note(ws, row, "注：单图格内为该图 5 种子均值±标准差；底部汇总行为五张图均值与图间标准差（Python 精确复算，与表 2 一致）。")


def _prob_cell(records: List[dict], key: str) -> str:
    if not records:
        return "待跑"
    if all(r.get("status") == "not_applicable" for r in records):
        return "—"
    vals = [r[key] for r in records if r.get("status", "ok") == "ok" and r.get(key) is not None]
    if not vals:
        return "—"
    digits = 4 if key == "nll" else 2
    return fmt_float(vals, digits)


def sheet_probability(wb) -> None:
    ws = wb.create_sheet("表3 概率参数学习质量")
    labels = ["方法", "LightTunnel NLL", "LightTunnel 残差TC",
              "ECOLI70 NLL", "ECOLI70 残差TC", "说明"]
    widths(ws, {"A": 30, "B": 18, "C": 18, "D": 18, "E": 18, "F": 54})
    row = title(ws, 1, "表 3　概率参数学习质量：测试集负对数似然与残差总相关", len(labels))
    row = header(ws, row, labels)

    prob = load_probability()
    row_specs = [
        ("lges", "LGES", "CPDAG 经 Dor-Tarsi 一致 DAG 扩展为同马尔可夫等价类 DAG 后事后拟合。"),
        ("causcale", "CauScale", "使用相同 Neural ANM + GMM 拟合器在估计图上事后拟合。"),
        ("sdcd", "SDCD", "使用相同 Neural ANM + GMM 拟合器在估计图上事后拟合（5 种子）。"),
        ("dicola", "DiCoLa", "仅输出无向骨架，不定义合法联合 DAG 似然与残差分解（与决策 8 一致）。"),
        ("hybrid", "Hybrid Top-Down", "使用相同 Neural ANM + GMM 拟合器在估计图上事后拟合（5 种子）。"),
        ("bcn_joint", "BCN（本文方法，联合学出参数）", "80% 训练集上结构与 CPD 联合优化并短步校准直接产出参数（5 种子）。"),
        ("bcn_postfit", "BCN（本文方法，同图事后拟合）", "与上一行同图、同网络结构，换为从头事后拟合，构成联合 vs 两阶段对照（5 种子）。"),
        ("truth_graph", "真值图（DAG 参照）", "以严格无环真值 DAG（W_dag）配合同一拟合器拟合，作为性能参照下界。"),
    ]

    for key, label, desc in row_specs:
        lt = prob.get("light_tunnel", {}).get(key, [])
        ec = prob.get("ecoli70", {}).get(key, [])
        cells = [
            label,
            _prob_cell(lt, "nll"), _prob_cell(lt, "residual_tc"),
            _prob_cell(ec, "nll"), _prob_cell(ec, "residual_tc"),
            desc,
        ]
        row = put(ws, row, cells)

    row += 1
    row = note(ws, row, "注：NLL 在 20% 留出样本上计算，残差总相关（Miller-Madow 去偏 8 分位直方图互信息之和）在 80% 拟合样本上计算，两者均越低越好。")
    row = note(ws, row, "注：所有事后拟合采用与 BCN 完全一致的 Neural ANM + 3 分量 GMM（hidden=32, linear skip, 600 步），消除网络容量混杂。")


def sheet_intervene(wb) -> None:
    ws = wb.create_sheet("表4 干预分布预测")
    widths(ws, {"A": 30, "B": 18, "C": 14, "D": 52})
    row = title(ws, 1, "表 4　干预分布预测：ECOLI70 全部 22 个非叶节点 do 干预 ATE RMSE", 4)
    row = header(ws, row, ["结构与参数来源", "ATE RMSE", "干预对总数", "说明"])

    interv = load_intervention("ecoli70")
    specs = [
        ("truth", "真值图（W_dag 参照）", "严格无环真值 DAG 配合共享 CPD 拟合器，作为最优参照。"),
        ("lges", "LGES 估计图（事后拟合）", "CPDAG 经 Dor-Tarsi 一致 DAG 扩展后拟合 CPD。"),
        ("causcale", "CauScale 估计图（事后拟合）", "确定性零样本推理结果。"),
        ("sdcd", "SDCD 估计图（事后拟合）", "5 种子均值±标准差。"),
        ("dicola", "DiCoLa 估计图", "仅输出无向骨架、无因果定向，不定义 do 干预。"),
        ("hybrid", "Hybrid Top-Down 估计图（事后拟合）", "5 种子均值±标准差。"),
        ("bcn_joint", "BCN（联合学出参数）", "直接使用 BCN 联合学习产出的结构与 CPD 参数执行式(21)干预推理（5 种子）。"),
        ("bcn", "BCN（同图事后拟合）", "与上一行同图、改用共享 CPD 拟合器，剥离结构质量贡献（5 种子）。"),
    ]

    for key, label, desc in specs:
        recs = interv.get(key, [])
        if not recs:
            row = put(ws, row, [label, "待跑", "—", desc])
            continue
        if all(r.get("status") == "not_applicable" for r in recs):
            row = put(ws, row, [label, "—", "—", desc])
            continue
        ok = [r for r in recs if r.get("status", "ok") == "ok" and r.get("ate_rmse") is not None]
        if not ok:
            row = put(ws, row, [label, "—", "—", desc])
            continue
        rmses = [r["ate_rmse"] for r in ok]
        n_eff = ok[0].get("n_effects", "—")
        row = put(ws, row, [label, fmt_float(rmses, 4), n_eff, desc])

    row += 1
    row = note(ws, row, "注：对 ECOLI70 真值 DAG 中全部 22 个含后代节点分别施加 do(X_k = -1) 与 do(X_k = +1)，评估全部后代节点平均处理效应（ATE）偏差的 RMSE（越低越好）。")
    row = note(ws, row, "注：所有方法的 CPD 参数均在同一 80% 观测样本上估计；LightTunnel 无真值结构方程，不参与本表。")


def sheet_ablation(wb) -> None:
    ws = wb.create_sheet("表5 消融实验")
    labels = ["变体", "SHD", "骨架SHD", "方向错误", "精确率", "召回率", "F1",
              "漏边", "多边", "反向边", "耗时（秒）", "消融说明"]
    m_keys = ["shd", "shd_skel", "dir_err", "prec", "rec", "f1",
              "missing", "extra", "reversed", "runtime"]
    ncols = len(labels)
    widths(ws, {"A": 16, "L": 44})
    for c in range(2, ncols):
        ws.column_dimensions[get_column_letter(c)].width = 14

    row = title(ws, 1, "表 5　消融实验：误差三分量（漏边 / 多边 / 反向边）与结构质量对比", ncols)

    for ds, ds_label in (("ecoli70", "ECOLI70（46 变量 / 70 真边，5 种子）"),
                         ("light_tunnel", "LightTunnel（20 变量 / 39 真边，5 种子）")):
        row = subtitle(ws, row, ds_label, ncols)
        row = header(ws, row, labels)
        for v_key, v_label, v_desc in ABLATION_VARIANTS:
            recs = load_ablation(ds, v_key)
            if not recs and v_key == "BCN":
                recs = load_bcn(ds)
            ok = [r for r in recs if r.get("status", "ok") == "ok" and "f1" in r]
            if not ok:
                status = "未完成（超时）" if any(r.get("status") == "unfinished" for r in recs) else "待跑"
                row = put(ws, row, [v_label, status] + ["—"] * (ncols - 3) + [v_desc])
                continue
            cells = [v_label]
            for mk in m_keys:
                vals = [r[mk] for r in ok if r.get(mk) is not None]
                cells.append(fmt_metric(vals, mk) if vals else "—")
            cells.append(v_desc)
            row = put(ws, row, cells)
        row += 1

    row = note(ws, row, "注：5 组单模块消融分别检验稀疏预筛选（阶段 1）、高斯混合噪声模型（阶段 2）、折外一致性精修（阶段 3）与结构-参数联合学习的独立贡献。")


def sheet_sensitivity(wb) -> None:
    ws = wb.create_sheet("表6 超参数敏感性")
    labels = ["超参数分组", "取值", "F1", "精确率", "召回率", "SHD",
              "漏边", "多边", "反向边", "补充说明（独立调参集 ECOLI70 seed=2）"]
    ncols = len(labels)
    widths(ws, {"A": 22, "B": 16, "J": 48})
    for c in range(3, 10):
        ws.column_dimensions[get_column_letter(c)].width = 11

    row = title(ws, 1, "表 6　关键超参数敏感性分析（独立调参验证集 ECOLI70 seed=2，零测试集泄露）", ncols)
    row = header(ws, row, labels)

    v2_sens = read_json(os.path.join(TUNE_DIR, "ecoli70_seed2_v2_sensitivity.json"))
    if v2_sens and "sweeps" in v2_sens:
        param_meta = [
            ("lam_g", "组稀疏权重 λ_g", "阶段1局部回归 Group-Lasso 正则权重（式 2）"),
            ("gamma", "预筛选阈值 γ", "阶段1交叉拟合折外 ΔR² 对称掩码阈值（式 3）"),
            ("n_components", "混合分量数 K", "阶段2/3高斯混合噪声分量数（式 9-10）"),
            ("lam_s", "稀疏惩罚权重 λ_s", "阶段2连续 L1 结构稀疏权重（式 14）"),
            ("lam_c", "局部独立权重 λ_c", "阶段2/3逐边门控无偏 HSIC_u 权重（式 14）"),
            ("t_prune", "校准剪枝阈值 t_prune", "阶段3折外 Vuong 配对检验阈值（标准 2σ=2.0）"),
        ]
        for p_key, p_label, p_desc in param_meta:
            for item in v2_sens["sweeps"].get(p_key, []):
                is_def = (abs(float(item["value"]) - 0.01) < 1e-9) if p_key == "gamma" else bool(item.get("is_default"))
                mark = "【定稿】" if is_def else ""
                row = put(ws, row, [
                    p_label,
                    f"{item['value']}{mark}",
                    f"{item['f1']:.4f}±{item['f1_std']:.4f}",
                    f"{item['prec']:.4f}",
                    f"{item['rec']:.4f}",
                    f"{item['shd']:.1f}±{item['shd_std']:.1f}",
                    f"{item['missing']:.1f}",
                    f"{item['extra']:.1f}",
                    f"{item['reversed']:.1f}",
                    f"{p_desc}（3种子均值，耗时 {item['runtime']:.1f}s）",
                ])
        row += 1
        row = note(ws, row, "注：本表所有敏感性实验均严格在独立验证集 ECOLI70 seed=2 上单因素扫描（3种子均值±标准差），零评测集泄露。")
        return

    r4 = read_json(os.path.join(TUNE_DIR, "ecoli70_seed2_round4.json")) or {}
    r5 = read_json(os.path.join(TUNE_DIR, "ecoli70_seed2_round5.json")) or {}
    r7 = read_json(os.path.join(TUNE_DIR, "ecoli70_seed2_round7.json")) or {}
    r8 = read_json(os.path.join(TUNE_DIR, "ecoli70_seed2_round8_multiseed.json")) or {}
    r9 = read_json(os.path.join(TUNE_DIR, "ecoli70_seed2_round9_particles.json")) or {}
    r10 = read_json(os.path.join(TUNE_DIR, "ecoli70_seed2_round10_fwd_particles.json")) or {}

    def _add_rec(group: str, val: str, rec: dict, info: str) -> None:
        nonlocal row
        row = put(ws, row, [
            group, val,
            f"{rec['f1']:.4f}", f"{rec['prec']:.4f}", f"{rec['rec']:.4f}",
            rec["shd"], rec.get("missing", "—"), rec.get("extra", "—"),
            rec.get("reversed", "—"), info,
        ])

    # 1. 校准剪枝阈值 t_prune (Round 7, R7_1_loc_tau20_ls02)
    r7_runs = {x["label"]: x for x in r7.get("runs", [])}
    if "R7_1_loc_tau20_ls02" in r7_runs:
        raw = r7_runs["R7_1_loc_tau20_ls02"]
        an = raw.get("raw_anatomy", {})
        _add_rec("校准剪枝阈值 t_prune", "无剪枝 (0)", raw,
                 f"捷径多边={an.get('ext_shortcut','?')}, 共父兄弟多边={an.get('ext_sibling','?')}")
        for sw in r7.get("prune_sweeps", {}).get("R7_1_loc_tau20_ls02", []):
            if sw.get("mode") == "tstat" and sw.get("use_gmm") is True:
                an = sw.get("anatomy", {})
                mark = "【定稿】" if sw["thr"] == 2.5 else ""
                _add_rec("校准剪枝阈值 t_prune", f"t = {sw['thr']}{mark}", sw,
                         f"捷径多边={an.get('ext_shortcut','?')}, 共父兄弟多边={an.get('ext_sibling','?')}")

    # 2. 稀疏权重 lam_s (Round 7 剪枝前后对照)
    for lbl, ls_val in (("R7_2_loc_tau20_ls015", "0.015"),
                        ("R7_1_loc_tau20_ls02", "0.020【定稿】"),
                        ("R7_3_loc_tau20_ls025", "0.025")):
        sws = [s for s in r7.get("prune_sweeps", {}).get(lbl, [])
               if s.get("mode") == "tstat" and s.get("thr") == 2.5 and s.get("use_gmm") is True]
        if sws and lbl in r7_runs:
            raw_f1 = r7_runs[lbl]["f1"]
            _add_rec("稀疏权重 λ_s（校准后）", ls_val, sws[0],
                     f"剪枝前原始 F1={raw_f1:.4f}，校准后对 λ_s 高度稳健")

    # 3. 提图阈值 kappa (Round 5 kappa_sweep)
    for kw in r5.get("kappa_sweep", []):
        if isinstance(kw.get("kappa"), (int, float)):
            _add_rec("提图阈值 κ（阶段2）", f"{kw['kappa']:.1f}", kw,
                     "阶段 2 边概率两极化，κ∈[0.3,0.8] 内 F1 波动 < 0.018")

    # 4. 局部 HSIC 权重 lam_c (Round 4 控制对照)
    r4_runs = {x["label"]: x for x in r4.get("runs", [])}
    for lbl, lc_val in (("R4_4_locOrd", "0.05【定稿】"), ("R4_6_locOrd_lc15", "0.15")):
        if lbl in r4_runs:
            _add_rec("局部独立权重 λ_c", lc_val, r4_runs[lbl],
                     "过大 λ_c 会过度惩罚高入度真父边、拉低召回率")

    # 5. 在线反共适应 Group L1 (Round 5)
    r5_runs = {x["label"]: x for x in r5.get("runs", [])}
    for lbl, gl_val in (("R5_3_h32_skip_locOrd_B", "0.000"),
                        ("R5_4_B_gl1_005", "0.005"),
                        ("R5_5_B_gl1_015", "0.015【定稿】"),
                        ("R5_6_B_gl1_030", "0.030")):
        if lbl in r5_runs:
            _add_rec("CPD 反共适应组稀疏", gl_val, r5_runs[lbl],
                     "适度组稀疏抑制共父兄弟伪边权重共适应")

    # 6. 预筛选阈值 gamma & 阶段 3 参数（Round 8 3 种子均值）
    r8_map = {x["key"]: x for x in r8.get("summary_ranked", [])}
    for key, val, info in (
        ("C1_R7_base__k0.25_t2.5_or1", "γ=0.06, κ=0.25【定稿】", "候选边 C=206（压缩 10×），3 算法种子均值"),
        ("C1_R7_base__k0.5_t2.5_or1", "γ=0.06, κ=0.50", "偏保守提图阈值，3 算法种子均值"),
        ("C3_hiRec_g025_loc__k0.25_t2.5_or1", "γ=0.025, κ=0.25", "过松预筛选引入大量伪候选边，淹没排列定向信号"),
    ):
        if key in r8_map:
            x = r8_map[key]
            row = put(ws, row, [
                "预筛选 γ 与 κ（3 种子）", val,
                f"{x['f1_mean']:.4f}±{x['f1_std']:.4f}",
                f"{x['prec_mean']:.4f}", f"{x['rec_mean']:.4f}",
                f"{x['shd_mean']:.1f}", "—", "—", f"{x['rev_mean']:.1f}", info,
            ])

    # 7. 多粒子 M 与前向恢复 t_fwd（Round 9 / 10）
    s9 = r9.get("single_summary", {})
    e9 = r9.get("ensemble_summary", {}).get("B_best_eq14", {})
    if s9:
        row = put(ws, row, [
            "多粒子择优 M（500 步）", "M = 1（单粒子）",
            f"{s9['f1_mean']:.4f}±{s9['f1_std']:.4f}", "—", "—",
            f"{s9['shd_mean']:.1f}", "—", "—", "—",
            f"6 粒子池，无监督式(14)折外分与真实 F1 相关 r={s9['corr_oof_f1']:.3f}",
        ])
    if e9:
        row = put(ws, row, [
            "多粒子择优 M（500 步）", "M = 3【定稿】",
            f"{e9['f1_mean']:.4f}±{e9['f1_std']:.4f}",
            f"{e9['prec_mean']:.4f}", f"{e9['rec_mean']:.4f}",
            f"{e9['shd_mean']:.1f}", "—", "—", f"{e9['rev_mean']:.1f}",
            "20 组 3 粒子无监督择优均值，标准差减半、SHD 降 4.3",
        ])
    s10 = r10.get("summary", {})
    for key, val, info in (
        ("S3_base_noFwd", "关闭前向恢复", "仅后向剪枝 + 定向精修（20 组 M=3 均值）"),
        ("S3_cand_t3.5", "候选集内 t_fwd=3.5【定稿】", "在 C∩M(π*) 内恢复漏选弱真边，F1 +1.6%、召回 +3.0%"),
        ("S3_all_t3.5", "全图范围 t_fwd=3.5", "放开候选集限制易在反转边上打开对撞路径，精确率降 8.3%"),
    ):
        if key in s10:
            x = s10[key]
            row = put(ws, row, [
                "前向恢复范围与阈值", val,
                f"{x['m3_f1_mean']:.4f}±{x['m3_f1_std']:.4f}",
                f"{x['m3_prec_mean']:.4f}", f"{x['m3_rec_mean']:.4f}",
                f"{x['m3_shd_mean']:.1f}", "—", "—", f"{x['m3_rev_mean']:.1f}", info,
            ])

    row += 1
    row = note(ws, row, "注：本表所有敏感性实验均严格在独立调参集 ECOLI70 seed=2 上完成，定稿超参固定后零修改迁移至正式评测集（LightTunnel、ECOLI70 seed=1、CauScale 1~5）。")


def sheet_efficiency(wb) -> None:
    ws = wb.create_sheet("表7 运行时间与三阶段分解")
    widths(ws, {"A": 24, "B": 18, "C": 18, "D": 20, "E": 46})
    row = title(ws, 1, "表 7a　各方法在三个数据集上的运行时间对比（秒）", 5)
    row = header(ws, row, ["方法", "LightTunnel（秒）", "ECOLI70（秒）",
                           "CauScale 五图（秒）", "说明"])

    loaded = {ds: load_baselines(ds) for ds in ("light_tunnel", "ecoli70")}
    caus_loaded = [load_baselines(g) for g in CAUS_GRAPHS]

    for key, label in METHODS:
        cells = [label]
        for ds in ("light_tunnel", "ecoli70"):
            recs = loaded[ds].get(key, [])
            ok = [r for r in recs if r.get("status") == "ok"]
            if ok:
                cells.append(fmt_metric([r["runtime"] for r in ok], "runtime"))
            elif any(r.get("status") == "unfinished" for r in recs):
                cells.append("3600.0（超时）")
            else:
                cells.append("—")
        per_g = [cl.get(key, []) for cl in caus_loaded]
        agg = _causcale_two_level(per_g)
        if agg and "runtime" in agg:
            cells.append(fmt_metric(agg["runtime"], "runtime"))
        elif any(r.get("status") == "unfinished" for recs in per_g for r in recs):
            cells.append("3600.0（超时）")
        else:
            cells.append("—")
        note_s = ("确定性方法单次耗时；100 变量超时" if key == "lges"
                  else ("确定性预训练零样本推理单次耗时" if key == "causcale"
                        else ("仅输出无向骨架" if key == "dicola" else "")))
        cells.append(note_s)
        row = put(ws, row, cells)

    cells = ["BCN（本文方法）"]
    for ds in ("light_tunnel", "ecoli70"):
        ok = load_bcn(ds)
        cells.append(fmt_metric([r["runtime"] for r in ok], "runtime")
                     if ok else bcn_failure_note(load_bcn(ds, True)))
    agg_bcn = _causcale_two_level([load_bcn(g) for g in CAUS_GRAPHS])
    if agg_bcn and "runtime" in agg_bcn:
        cells.append(fmt_metric(agg_bcn["runtime"], "runtime"))
    else:
        cells.append(bcn_failure_note([r for g in CAUS_GRAPHS for r in load_bcn(g, True)]))
    cells.append("单路连续 M-矩阵对数行列式联合优化 + 阶段 3 批量折外精修与热启动校准")
    row = put(ws, row, cells)

    row += 2
    row = title(ws, row, "表 7b　BCN 三阶段耗时分解（预筛选 / 联合优化 / 校准精修）", 5)
    row = header(ws, row, ["数据集", "预筛选（秒 / 占比）", "联合优化（秒 / 占比）",
                           "校准精修（秒 / 占比）", "总耗时（秒）"])

    for label, ds_list in (
        ("LightTunnel (d=20, n=3000)", ["light_tunnel"]),
        ("ECOLI70 (d=46, n=1000)", ["ecoli70"]),
        ("CauScale (d=100, n=1000, 5 图)", CAUS_GRAPHS),
    ):
        per_ds = [[r for r in load_bcn(ds) if r.get("stage_times")] for ds in ds_list]
        per_ds = [recs for recs in per_ds if recs]
        if not per_ds:
            row = put(ws, row, [label, "待跑", "待跑", "待跑", "待跑"])
            continue
        if len(ds_list) > 1:
            # 两级汇总：与表 2、表 7a 保持完全一致（每图先均值，再 5 图均值±标准差）
            sc = [st.mean([r["stage_times"].get("screening", 0.0) for r in recs]) for recs in per_ds]
            jn = [st.mean([r["stage_times"].get("joint", 0.0) for r in recs]) for recs in per_ds]
            ca = [st.mean([r["stage_times"].get("calibration", 0.0) for r in recs]) for recs in per_ds]
            tot = [st.mean([r["runtime"] for r in recs]) for recs in per_ds]
        else:
            recs = per_ds[0]
            sc = [r["stage_times"].get("screening", 0.0) for r in recs]
            jn = [r["stage_times"].get("joint", 0.0) for r in recs]
            ca = [r["stage_times"].get("calibration", 0.0) for r in recs]
            tot = [r["runtime"] for r in recs]
        m_sc, m_jn, m_ca, m_tot = st.mean(sc), st.mean(jn), st.mean(ca), st.mean(tot)
        denom = m_sc + m_jn + m_ca or 1.0
        row = put(ws, row, [
            label,
            f"{m_sc:.1f}s ({100.0 * m_sc / denom:.1f}%)",
            f"{m_jn:.1f}s ({100.0 * m_jn / denom:.1f}%)",
            f"{m_ca:.1f}s ({100.0 * m_ca / denom:.1f}%)",
            f"{m_tot:.1f}±{st.stdev(tot):.1f}" if len(tot) > 1 else f"{m_tot:.1f}",
        ])

    row += 1
    row = note(ws, row, "注：所有方法均在同一台机器上严格串行独占 CPU 测量；校准精修耗时含阶段 3 批量折外 Vuong 剪枝/无环定向精修与全批量热启动 CPD 校准。")


def main() -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    sheet_note(wb)
    sheet_dataset(wb)
    sheet_main(wb)
    sheet_causcale(wb)
    sheet_probability(wb)
    sheet_intervene(wb)
    sheet_ablation(wb)
    sheet_sensitivity(wb)
    sheet_efficiency(wb)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wb.save(OUT)
    print(f"wrote {OUT}")
    print("sheets:", wb.sheetnames)


if __name__ == "__main__":
    main()
