"""生成实验结果汇总表。

数据来源：

* 基线的结构指标从 ``results/baselines/<数据集>/<方法>[_seedN].json`` 读取，
  一个方法对应多条记录，对应它的各个种子；
* BCN 自身的结构指标从 ``results/bcn/<数据集>/seed<N>.json`` 读取；
* 概率质量与干预验证的结果从 ``results/probability`` 读取，
  命名为 ``<数据集>_<方法>[_seedN].json`` 与 ``intervene_<数据集>_<来源>.json``。

除 LGES 外的方法在每个数据集上用 5 个种子各跑一次，表中报均值与标准差；
LGES 是离散搜索不抽随机数，只跑一次。

运行：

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
from paths import PROJECT_ROOT, REPOS_ROOT


ROOT = PROJECT_ROOT
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "实验结果表.xlsx")

HEADER_FILL = PatternFill("solid", fgColor="DCE6F1")
FONT = Font(name="宋体", size=11)
FONT_BOLD = Font(name="宋体", size=11, bold=True)
ALIGN_CENTER = Alignment(horizontal="center", vertical="center")

METHODS = [
    ("lges", "LGES"),
    ("losam", "LoSAM"),
    ("sdcd", "SDCD"),
    ("dicola", "DiCoLa"),
    ("hybrid", "Hybrid Top-Down"),
]

# 除 LGES 外的方法在每个数据集上用 5 个种子各跑一次，表中报均值与标准差。
# LGES 是离散搜索，不抽随机数，换种子得到的是同一张图，所以只跑一次。
REPEATS = 5

DATASETS = [
    ("light_tunnel", "LightTunnel", 20, 3000, 39, "马尔可夫等价类（37 条可定向 + 2 条无向）",
     "Causal Chamber 光隧道官方参考实验"),
    ("ecoli70", "ECOLI70", 46, 1000, 70, "马尔可夫等价类（45 条可定向 + 25 条无向）",
     "bnlearn 官方 ECOLI70 图结构 + 非线性非高斯机制"),
    ("causcale_nl_1", "CauScale-NL", 100, 1000, 391, "马尔可夫等价类（382 条可定向 + 9 条无向）",
     "CauScale 官方生成脚本，sigmoid_add 非线性机制"),
]

# 概率质量：同一套 Neural ANM + GMM 拟合器在各方法的估计结构上事后拟合，
# 结果读自 results/probability 目录下的 json 文件。
PROB_DIR = os.path.join(RESULTS, "probability")


def load_probability() -> Dict[str, Dict[str, List[dict]]]:
    """读入概率质量结果，按数据集与方法归拢所有种子的结果。

    结果文件名形如 ``light_tunnel_sdcd.json``（种子 0）与
    ``light_tunnel_sdcd_seed1.json``（种子 1）。文件里没有写数据集与方法，
    所以从文件名推断：数据集是开头的一段，方法名在中间，种子在末尾。
    """
    out: Dict[str, Dict[str, List[dict]]] = {}
    if not os.path.isdir(PROB_DIR):
        return out
    for name in sorted(os.listdir(PROB_DIR)):
        if not name.endswith(".json") or name.startswith("intervene_"):
            continue
        rec = read_json(os.path.join(PROB_DIR, name))
        if not rec or "nll" not in rec:
            continue
        stem = name[:-len(".json")]
        dataset, method = _split_prob_name(stem)
        if not dataset or not method:
            continue
        rec.setdefault("dataset", dataset)
        rec.setdefault("method", method)
        out.setdefault(dataset, {}).setdefault(method, []).append(rec)
    for per_method in out.values():
        for recs in per_method.values():
            recs.sort(key=lambda r: r.get("seed", 0))
    return out


def _split_prob_name(stem: str) -> Tuple[str, str]:
    """从概率质量结果的文件名里分出数据集名与方法名。

    文件名是 ``<数据集>_<方法>[_seedN]``。数据集名本身可能带下划线
    （light_tunnel、causcale_nl_1），所以从右往左按已知的方法名匹配。
    除了五个对比方法，BCN 的三行对照也有固定的名字。
    """
    known = [(m, m) for m, _ in METHODS] + [
        ("bcn_joint", "bcn_joint"),
        ("bcn_postfit", "bcn_postfit"),
        ("truth_graph", "truth_graph"),
    ]
    for method, _label in known:
        for suffix in ("",) + tuple(f"_seed{i}" for i in range(1, 16)):
            if stem.endswith(f"_{method}{suffix}"):
                return stem[: -len(f"_{method}{suffix}")], method
    return "", ""


def load_intervention() -> Dict[str, dict]:
    """读入干预验证结果。

    干预结果的文件名形如 intervene_<数据集>_<结构来源>.json，
    结构来源既写进文件里的 structure 字段，也从文件名兜底推断，
    这样 bcn/intervene.py 直接产出的结果同样能被读到。
    """
    out: Dict[str, dict] = {}
    if not os.path.isdir(PROB_DIR):
        return out
    for name in sorted(os.listdir(PROB_DIR)):
        if not name.startswith("intervene_") or not name.endswith(".json"):
            continue
        rec = read_json(os.path.join(PROB_DIR, name))
        if not rec:
            continue
        stem = name[len("intervene_"):-len(".json")]
        parts = stem.split("_")
        source = parts[-1] if parts else stem
        rec.setdefault("structure", source)
        rec.setdefault("note", "")
        out[rec["structure"]] = rec
    return out


# ---------------------------------------------------------------- 读取结果

def read_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_baselines(dataset: str) -> Dict[str, List[dict]]:
    """读入一个数据集上各方法的结构指标，按方法归拢所有种子的结果。

    结果文件名形如 ``sdcd.json``（种子 0）与 ``sdcd_seed1.json``（种子 1），
    一个方法可能对应多条记录。
    """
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
    """How to label a data set where no BCN seed produced metrics."""
    if any(r.get("status") == "unfinished" for r in records):
        return "未完成（超时）"
    if any(r.get("status") == "failed" for r in records):
        return "未完成（报错）"
    return fallback


def load_bcn(dataset: str, all_status: bool = False) -> List[dict]:
    """读入 BCN 在一个数据集上各个种子的结构指标。

    默认只返回跑完的种子；all_status 为真时连同超时记录一起返回，
    用于区分「还没跑」和「跑了但超时」。
    """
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


# ---------------------------------------------------------------- 表格工具

def title(ws, row: int, text: str, ncols: int) -> int:
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = FONT_BOLD
    cell.fill = HEADER_FILL
    cell.alignment = ALIGN_CENTER
    for c in range(2, ncols + 1):
        ws.cell(row=row, column=c).fill = HEADER_FILL
    return row + 1


def header(ws, row: int, labels: List[str]) -> int:
    for i, lab in enumerate(labels, start=1):
        cell = ws.cell(row=row, column=i, value=lab)
        cell.font = FONT_BOLD
        cell.fill = HEADER_FILL
        cell.alignment = ALIGN_CENTER
    return row + 1


def put(ws, row: int, values, formats: Optional[List[str]] = None) -> int:
    for i, value in enumerate(values, start=1):
        cell = ws.cell(row=row, column=i, value=value)
        cell.font = FONT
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


# 各指标的小数位：结构误差与边数是整数，比例类指标保留四位。
METRIC_DIGITS = {"shd": 0, "shd_skel": 0, "dir_err": 0, "n_edges_est": 0,
                 "prec": 4, "rec": 4, "f1": 4, "runtime": 1}


def fmt_pair(values: List[float], digits: int = 4) -> str:
    """把一组数写成「均值±标准差」的形式。

    只有一个数时只写均值；标准差为零时不重复写出零，
    因为那说明各次运行结果完全相同，写出来只是噪声。
    """
    if not values:
        return "—"
    m = st.mean(values)
    if len(values) == 1:
        return f"{m:.{digits}f}"
    sd = st.stdev(values)
    if sd == 0:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f}±{sd:.{digits}f}"


# ---------------------------------------------------------------- 各张表

def sheet_note(wb) -> None:
    """说明页：口径、数据来源与当前完成状态。"""
    ws = wb.create_sheet("说明")
    widths(ws, {"A": 18, "B": 108})
    row = title(ws, 1, "实验结果表说明", 2)

    rows = [
        ("文件用途",
         "本表汇总贝叶斯因果网方法与五个对比方法在三个数据集上的结构恢复、概率参数学习、"
         "干预分布预测与运行时间结果，对应论文实验章节的表 1 至表 7。"),
        ("数据集",
         "LightTunnel（20 变量，真实物理观测）、ECOLI70（46 变量，bnlearn 官方图结构配非线性"
         "非高斯机制）、CauScale-NL（100 变量，CauScale 官方生成脚本的 sigmoid_add 机制，"
         "共五张独立图）。"),
        ("对比方法",
         "LGES、LoSAM、SDCD、DiCoLa、Hybrid Top-Down，均使用作者公开实现。"
         "LGES 采用其论文报告结果时所用的 ConservativeInsert 策略。"),
        ("运行次数",
         f"除 LGES 外的每个方法在每个数据集上用 {REPEATS} 个种子各跑一次，"
         "表中报均值与标准差。LGES 是离散搜索，不抽随机数，"
         "换种子得到同一张图，故只跑一次。"),
        ("超时上限",
         "基线每次运行设 3600 秒上限，BCN 为 7200 秒，超时的方法在表中记为「未完成（超时）」。"),
        ("DiCoLa 口径",
         "DiCoLa 输出部分祖先图，端点含圆头标记，且其官方实现只输出合并后的骨架、不作定向，"
         "故结构汉明距离与方向错误对它没有定义，表中记为「—」。"),
        ("表 2 数据来源",
         "各方法的结构指标直接读自结果目录下的 json 文件。"),
        ("表 3 与表 4 数据来源",
         "概率质量与干预验证的结果读自 results/probability 目录下的 json 文件，"
         "与结构指标用同一种格式存放，便于逐项核对。"),
        ("当前完成状态",
         "本表在五个对比方法与 BCN 全部跑完后填写；未跑完的项目在对应格记为"
         "「未完成（超时）」或「待跑」，不留空也不填估算值。"),
        ("BCN 侧的口径",
         "BCN 的超参数在 ECOLI70 的独立调参样本上选定，"
         "正式实验使用与基线相同的数据，参数取值记入超参数敏感性一节。"),
    ]
    for key, text in rows:
        cell = ws.cell(row=row, column=1, value=key)
        cell.font = FONT_BOLD
        cell.alignment = Alignment(vertical="top")
        cell = ws.cell(row=row, column=2, value=text)
        cell.font = FONT
        cell.alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[row].height = 46
        row += 1


def sheet_dataset(wb) -> None:
    """表 1：数据集统计。"""
    ws = wb.create_sheet("表1 数据集统计")
    widths(ws, {"A": 16, "B": 10, "C": 12, "D": 10, "E": 36, "F": 42})
    row = title(ws, 1, "表 1　实验数据集统计", 6)
    row = header(ws, row, ["数据集", "变量数", "样本数", "真值边数", "真值形式", "来源"])
    for key, name, n_nodes, n_rows, n_edges, form, source in DATASETS:
        row = put(ws, row, [name, n_nodes, n_rows, n_edges, form, source])
    row += 1
    row = note(ws, row, "注：观测数据只能识别马尔可夫等价类，故真值一律以等价类代表参与评测。")
    row = note(ws, row, "CauScale-NL 五张图的真值边数分别为 391、413、413、421、398，"
                        "等价类代表中可定向边分别为 382、404、408、415、385，其余 5 至 13 条保持无向。")


def sheet_main(wb) -> None:
    """表 2：结构恢复能力主表，三数据集 × 六方法 + BCN。"""
    ws = wb.create_sheet("表2 结构恢复能力")
    metrics = ["SHD", "骨架SHD", "方向错误", "精确率", "召回率", "F1", "预测边数", "耗时（秒）"]
    ncols = 1 + len(metrics) * 3
    widths(ws, {"A": 26})
    for c in range(2, ncols + 1):
        ws.column_dimensions[get_column_letter(c)].width = 12

    row = title(ws, 1, "表 2　结构恢复能力：三个数据集上的对比", ncols)

    group_row = row
    ws.cell(row=row, column=1, value="方法").font = FONT_BOLD
    ws.cell(row=row, column=1).fill = HEADER_FILL
    ws.cell(row=row, column=1).alignment = ALIGN_CENTER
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

    loaded = {ds: load_baselines(ds) for ds, _, _, _, _, _, _ in DATASETS}
    caus_graphs = [f"causcale_nl_{k}" for k in range(1, 6)]

    formats = [None] + ["0", "0", "0", "0.0000", "0.0000", "0.0000", "0", "0.0"] * 3

    for key, label in METHODS:
        cells = [label]
        for gi, (ds, _l, _n, _r, _e, _f, _s) in enumerate(DATASETS):
            if ds == "causcale_nl_1":
                # CauScale-NL 这一列汇总五张独立图，每张图内再取各种子的均值，
                # 最后报五图的均值与标准差。
                per_graph = [load_baselines(g).get(key, []) for g in caus_graphs]
                ok = [r for recs in per_graph for r in recs if r.get("status") == "ok"]
                if not ok:
                    if any(r.get("status") == "unfinished"
                           for recs in per_graph for r in recs):
                        cells += ["未完成（超时）"] * len(metrics)
                    else:
                        cells += ["未完成"] * len(metrics)
                    continue
                # 先把每张图内的各个种子平均成一个数，再对五张图求均值与标准差。
                per_graph_means = []
                for recs in per_graph:
                    okg = [r for r in recs if r.get("status") == "ok"]
                    if not okg:
                        continue
                    per_graph_means.append({
                        k: st.mean([r[k] for r in okg if r.get(k) is not None])
                        for k in ("shd", "shd_skel", "dir_err", "prec", "rec",
                                  "f1", "n_edges_est", "runtime")
                        if any(r.get(k) is not None for r in okg)})
                for m in metrics:
                    key_m = {"SHD": "shd", "骨架SHD": "shd_skel", "方向错误": "dir_err",
                             "精确率": "prec", "召回率": "rec", "F1": "f1",
                             "预测边数": "n_edges_est"}.get(m)
                    if key_m:
                        vals = [g[key_m] for g in per_graph_means
                                if g.get(key_m) is not None]
                        cells.append(fmt_pair(vals, METRIC_DIGITS[key_m])
                                     if vals else "—")
                    else:
                        vals = [g["runtime"] for g in per_graph_means
                                if g.get("runtime") is not None]
                        cells.append(fmt_pair(vals, 1) if vals else "—")
                continue
            recs = loaded[ds].get(key, [])
            if not recs:
                cells += ["—"] * len(metrics)
                continue
            ok = [r for r in recs if r.get("status") == "ok"]
            if not ok:
                if any(r.get("status") == "unfinished" for r in recs):
                    cells += ["未完成（超时）"] + ["—"] * 6 + ["3600.0"]
                else:
                    cells += ["未完成（报错）"] + ["—"] * 6 + [
                        round(recs[0].get("runtime") or 0, 2)]
                continue
            # DiCoLa 输出部分祖先图且只输出骨架，SHD 与方向错误在结果文件里为空。
            for m in metrics:
                key_m = {"SHD": "shd", "骨架SHD": "shd_skel", "方向错误": "dir_err",
                         "精确率": "prec", "召回率": "rec", "F1": "f1",
                         "预测边数": "n_edges_est"}.get(m)
                if key_m:
                    vals = [r.get(key_m) for r in ok if r.get(key_m) is not None]
                    cells.append(fmt_pair(vals, METRIC_DIGITS[key_m])
                                 if vals else "—")
                else:
                    vals = [r.get("runtime") for r in ok]
                    cells.append(fmt_pair(vals, 1))
        row = put(ws, row, cells, formats)

    # BCN 一行：读入各个种子的结果，与基线同样报均值与标准差。
    cells = ["BCN（本文方法）"]
    for gi, (ds, _l, _n, _r, _e, _f, _s) in enumerate(DATASETS):
        if ds == "causcale_nl_1":
            per_graph = [load_bcn(g) for g in caus_graphs]
            if not any(per_graph):
                all_recs = [r for g in caus_graphs for r in load_bcn(g, True)]
                cells += [bcn_failure_note(all_recs)] * len(metrics)
                continue
            per_graph_means = []
            for recs in per_graph:
                if not recs:
                    continue
                per_graph_means.append({
                    k: st.mean([r[k] for r in recs if r.get(k) is not None])
                    for k in ("shd", "shd_skel", "dir_err", "prec", "rec",
                              "f1", "n_edges_est", "runtime")
                    if any(r.get(k) is not None for r in recs)})
            for m in metrics:
                key_m = {"SHD": "shd", "骨架SHD": "shd_skel", "方向错误": "dir_err",
                         "精确率": "prec", "召回率": "rec", "F1": "f1",
                         "预测边数": "n_edges_est"}.get(m)
                if key_m:
                    vals = [g[key_m] for g in per_graph_means if g.get(key_m) is not None]
                    cells.append(fmt_pair(vals, METRIC_DIGITS[key_m])
                                 if vals else "—")
                else:
                    vals = [g["runtime"] for g in per_graph_means if g.get("runtime") is not None]
                    cells.append(fmt_pair(vals, 1) if vals else "—")
            continue
        recs = load_bcn(ds)
        if not recs:
            cells += [bcn_failure_note(load_bcn(ds, True))] * len(metrics)
            continue
        for m in metrics:
            key_m = {"SHD": "shd", "骨架SHD": "shd_skel", "方向错误": "dir_err",
                     "精确率": "prec", "召回率": "rec", "F1": "f1",
                     "预测边数": "n_edges_est"}.get(m)
            if key_m:
                vals = [r.get(key_m) for r in recs if r.get(key_m) is not None]
                cells.append(fmt_pair(vals, METRIC_DIGITS[key_m])
                             if vals else "—")
            else:
                vals = [r.get("runtime") for r in recs if r.get("runtime") is not None]
                cells.append(fmt_pair(vals, 1) if vals else "—")
    row = put(ws, row, cells, formats)

    row += 1
    row = note(ws, row, f"注：除 LGES 外的每个方法在每个数据集上用 {REPEATS} 个种子各跑一次，"
                        "表中报均值与标准差。LGES 是离散搜索，不抽随机数，"
                        "换种子得到同一张图，故只跑一次。")
    row = note(ws, row, "注：CauScale-NL 一列是五张独立图上的均值与标准差，"
                        "其中每张图先对其各个种子取均值；"
                        "其中的标准差反映图与图之间的差异，"
                        "不是同一份数据重复运行的波动；逐图结果见表 2 附 2。")


def sheet_causcale(wb) -> None:
    """表 2 附 2：CauScale-NL 逐图结果。"""
    ws = wb.create_sheet("表2附2 CauScale-NL逐图")
    labels = ["图编号", "SHD", "骨架SHD", "方向错误", "精确率", "召回率", "F1",
              "预测边数", "真值边数", "耗时（秒）"]
    ncols = len(labels)
    widths(ws, {"A": 30})
    for c in range(2, ncols + 1):
        ws.column_dimensions[get_column_letter(c)].width = 12

    row = title(ws, 1, "表 2 附 2　CauScale-NL 逐图结果（100 变量，1000 行）", ncols)
    formats = [None, "0", "0", "0", "0.0000", "0.0000", "0.0000", "0", "0", "0.0"]
    graphs = [f"causcale_nl_{k}" for k in range(1, 6)]
    truth_edges = [391, 413, 413, 421, 398]

    for key, label in METHODS:
        row = title(ws, row, label, ncols)
        row = header(ws, row, labels)
        first = row
        count = 0
        for gi, g in enumerate(graphs):
            recs = load_baselines(g).get(key, [])
            ok = [r for r in recs if r.get("status") == "ok"]
            if not ok:
                # 未完成的图仍标出真值边数，便于看清该图的数据规模。
                row = put(ws, row, [gi + 1] + ["未完成"] * 8 + [truth_edges[gi]],
                          formats)
                continue
            count += 1
            # 每格是该图上各个种子的均值与标准差。
            cells = [gi + 1]
            for key_m in ("shd", "shd_skel", "dir_err", "prec", "rec",
                          "f1", "n_edges_est"):
                vals = [r.get(key_m) for r in ok if r.get(key_m) is not None]
                cells.append(fmt_pair(vals, METRIC_DIGITS[key_m])
                             if len(vals) > 1
                             else (f"{vals[0]:.{METRIC_DIGITS[key_m]}f}"
                                   if vals else "—"))
            cells.append(truth_edges[gi])
            runtimes = [r.get("runtime") for r in ok if r.get("runtime") is not None]
            cells.append(round(st.mean(runtimes), 2) if runtimes else "—")
            row = put(ws, row, cells, formats)
        last = row - 1
        if count:
            row = put(ws, row, ["已跑图均值"] + [f"=AVERAGE({get_column_letter(c)}{first}:"
                                          f"{get_column_letter(c)}{last})"
                                          for c in range(2, ncols + 1)], formats)
            row = put(ws, row, ["已跑图标准差"] + [f"=STDEV({get_column_letter(c)}{first}:"
                                            f"{get_column_letter(c)}{last})"
                                            for c in range(2, ncols + 1)], formats)
        else:
            row = put(ws, row, ["全部未完成"] + ["—"] * 9, formats)
        row += 1

    row = note(ws, row, "注：五张图是五份不同的数据，不是同一份数据的五次重复。"
                        "每格是该图上各个种子的均值与标准差，"
                        "已跑图均值与标准差反映图与图之间的差异。")


def _prob_pair(records: List[dict], key: str) -> List[str]:
    """一组概率质量结果里的某个量，写成「均值±标准差」。"""
    vals = [r.get(key) for r in records if r.get(key) is not None]
    if not vals:
        return ["—"]
    digits = 4 if key == "nll" else 2
    return [fmt_pair(vals, digits)]


def _prob_one(records: List[dict], key: str) -> str:
    """一组概率质量结果里的某个量，只写均值。"""
    vals = [r.get(key) for r in records if r.get(key) is not None]
    if not vals:
        return "待跑"
    digits = 4 if key == "nll" else 2
    return f"{st.mean(vals):.{digits}f}"


def sheet_probability(wb) -> None:
    """表 3：概率参数学习质量。"""
    ws = wb.create_sheet("表3 概率参数学习质量")
    labels = ["方法", "LightTunnel NLL", "LightTunnel 残差TC",
              "ECOLI70 NLL", "ECOLI70 残差TC", "说明"]
    widths(ws, {"A": 26, "B": 16, "C": 18, "D": 16, "E": 18, "F": 52})
    row = title(ws, 1, "表 3　概率参数学习质量：测试集负对数似然与残差总相关", len(labels))
    row = header(ws, row, labels)

    prob = load_probability()
    for key, label in METHODS:
        lt = prob.get("light_tunnel", {}).get(key, [])
        ec = prob.get("ecoli70", {}).get(key, [])
        cells = [label]
        cells += _prob_pair(lt, "nll") + _prob_pair(lt, "residual_tc")
        cells += _prob_pair(ec, "nll") + _prob_pair(ec, "residual_tc")
        cells.append("该方法在两个数据集上均未产出估计图，无法参与概率质量比较。"
                     if key == "losam" and not lt and not ec else "")
        row = put(ws, row, cells, [None, "0.0000", "0.00", "0.0000", "0.00", None])

    joint = prob.get("ecoli70", {}).get("bcn_joint", [])
    post = prob.get("ecoli70", {}).get("bcn_postfit", [])
    cells = ["BCN（本文方法，联合学出参数）", "待跑", "待跑",
             _prob_one(joint, "nll"), _prob_one(joint, "residual_tc"),
             "ECOLI70 调参验证样本（seed=2）。"]
    row = put(ws, row, cells, [None, "0.0000", "0.00", "0.0000", "0.00", None])

    cells = ["BCN（本文方法，同图事后拟合）", "待跑", "待跑",
             _prob_one(post, "nll"), _prob_one(post, "residual_tc"),
             "与上一行同一张结构，只换参数拟合方式，用作两阶段对照。"]
    row = put(ws, row, cells, [None, "0.0000", "0.00", "0.0000", "0.00", None])

    truth_graph = prob.get("ecoli70", {}).get("truth_graph", [])
    cells = ["真值图（参照）", "—", "—",
             _prob_one(truth_graph, "nll"),
             _prob_one(truth_graph, "residual_tc"),
             "以真值结构拟合同一套参数，作为该拟合器在本数据集上的表现参照。"]
    row = put(ws, row, cells, [None, "0.0000", "0.00", "0.0000", "0.00", None])

    row += 1
    row = note(ws, row, "注：负对数似然在留出样本上计算，残差总相关在拟合样本上计算，"
                        "两者都是越低越好。")
    row = note(ws, row, "注：五个对比方法的参数均由同一套 Neural ANM 加高斯混合模型的拟合器"
                        "在各方法自己的估计结构上事后拟合，BCN 用联合学习直接得到的参数。")


def sheet_intervene(wb) -> None:
    """表 4：干预分布预测。"""
    ws = wb.create_sheet("表4 干预分布预测")
    widths(ws, {"A": 26, "B": 18, "C": 46})
    row = title(ws, 1, "表 4　干预分布预测：干预后下游节点均值的 RMSE", 3)
    row = header(ws, row, ["结构来源", "ATE RMSE", "说明"])
    interv = load_intervention()
    # 先把已跑出的干预结果按结构来源列出来，再把没跑的结构补成待跑。
    label_of = {"truth": "真值图（参照）", "lges": "LGES 估计图",
                "losam": "LoSAM 估计图",
                "sdcd": "SDCD 估计图", "dicola": "DiCoLa 估计图",
                "hybrid": "Hybrid Top-Down 估计图", "bcn": "BCN（本文方法）"}
    for source in ("truth", "lges"):
        rec = interv.get(source)
        row = put(ws, row, [label_of.get(source, source),
                            rec["ate_rmse"] if rec else "待跑",
                            rec["note"] if rec else ""],
                  [None, "0.0000", None])
    for key, label in METHODS:
        if key == "lges":
            continue
        rec = interv.get(key)
        row = put(ws, row, [label_of.get(key, f"{label} 估计图"),
                            rec["ate_rmse"] if rec else "待跑",
                            rec["note"] if rec else ""],
                  [None, "0.0000", None])
    rec = interv.get("bcn")
    row = put(ws, row, [label_of["bcn"],
                        rec["ate_rmse"] if rec else "待跑",
                        rec["note"] if rec else ""],
              [None, "0.0000", None])
    row += 1
    row = note(ws, row, "注：干预量为 do(X_k = v)，比较干预后各下游节点均值与真值机制采样的偏差。")
    row = note(ws, row, "注：LightTunnel 没有真值条件概率分布，该数据集不参与本表。")


def sheet_efficiency(wb) -> None:
    """表 7：运行时间。"""
    ws = wb.create_sheet("表7 运行时间")
    widths(ws, {"A": 26, "B": 18, "C": 18, "D": 20, "E": 44})
    row = title(ws, 1, "表 7　各方法在各数据集上的运行时间", 5)
    row = header(ws, row, ["方法", "LightTunnel（秒）", "ECOLI70（秒）",
                           "CauScale-NL 图 1（秒）", "说明"])
    loaded = {ds: load_baselines(ds) for ds, _, _, _, _, _, _ in DATASETS}

    for key, label in METHODS:
        cells = [label]
        for ds, _, _, _, _, _, _ in DATASETS:
            recs = loaded[ds].get(key, [])
            ok = [r for r in recs if r.get("status") == "ok"]
            if ok:
                runtimes = [r.get("runtime") or 0 for r in ok]
                cells.append(round(st.mean(runtimes), 2))
            elif any(r.get("status") == "unfinished" for r in recs):
                cells.append("3600.0（超时）")
            elif recs:
                cells.append(f"{round(recs[0].get('runtime') or 0, 2)}（报错）")
            else:
                cells.append("—")
        cells.append("")
        row = put(ws, row, cells, [None, "0.00", "0.00", "0.00", None])

    cells = ["BCN（本文方法）"]
    for ds, _, _, _, _, _, _ in DATASETS:
        ok = load_bcn(ds)
        if ok:
            cells.append(round(st.mean([r["runtime"] for r in ok]), 2))
        else:
            cells.append(bcn_failure_note(load_bcn(ds, True)))
    cells.append("超时上限为 7200 秒，与基线的 3600 秒不同。")
    row = put(ws, row, cells, [None, "0.00", "0.00", "0.00", None])

    row += 1
    row = note(ws, row, "注：所有方法在同一台机器上按同样方式串行测量，"
                        "运行时间不含模块加载开销。表中为各次运行的平均耗时。")
    row = note(ws, row, "注：基线的超时上限为 3600 秒，BCN 为 7200 秒。")


def main() -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    sheet_note(wb)
    sheet_dataset(wb)
    sheet_main(wb)
    sheet_causcale(wb)
    sheet_probability(wb)
    sheet_intervene(wb)
    sheet_efficiency(wb)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wb.save(OUT)
    print(f"wrote {OUT}")
    print("sheets:", wb.sheetnames)


if __name__ == "__main__":
    main()
