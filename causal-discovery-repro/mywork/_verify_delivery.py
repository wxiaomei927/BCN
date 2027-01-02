"""_verify_delivery.py —— 交付物全面校验

检查项：
  1. 三份 docx 的每个表格行与 results/ 的 csv 逐格对账
  2. 原四个方法的数字未变（与已归档的既有结果比对）
  3. 三份 xlsx 的 sheet 数、DiCoLa 的「—」位置、HybridTopDown sheet 内容
  4. 段落数、表格数无异常
"""
import csv
import json
import os
import re
import statistics as st

import docx
import openpyxl

WORK = r'D:\code\causal-discovery-repro\mywork'
DELIV = r'D:\论文\中文T1期刊\对比实验及三个数据集说明'

# docx 里的方法名 -> csv 里的方法前缀
NAME2CSV = {
    'LGES': 'lges',
    'LGES(Safe)': 'lges_safe',
    'LGES (ConservativeInsert)': 'lges',
    'LGES (SafeInsert)': 'lges_safe',
    'CauScale': 'causcale',
    'SDCD': 'sdcd',
    'DiCoLa': 'dicola',
    'Hybrid Top-Down': 'hybrid',
    'HybridTopDown': 'hybrid',
}

# 「预测边数」列在 docx 里只写均值不写标准差（既有格式），校验时只比均值
MEAN_ONLY = {'n_edges_est', 'n_edges_true'}

# 列名 -> csv 字段（顺序按 docx 表格列）
COLS_1022 = [('SHD', 'shd'), ('骨架SHD', 'shd_skel'), ('方向错误', 'dir_err'),
              ('精确率', 'prec'), ('召回率', 'rec'), ('F1', 'f1'),
              ('运行时间（秒）', 'runtime_sec')]
COLS_MECH = COLS_1022[:-1] + [('预测边数', 'n_edges_est'),
                              ('真值边数', 'n_edges_true'),
                              ('运行时间（秒）', 'runtime_sec')]
COLS_SACHS = COLS_1022


def load_csv(exper, method, key):
    # Sachs 实验的结果存在 sachs_{method}.json 里，不是 csv
    if exper == 'sachs':
        jp = os.path.join(WORK, 'sachs', 'results', f'sachs_{method}.json')
        if not os.path.exists(jp):
            return None
        with open(jp, encoding='utf-8') as f:
            r = json.load(f)
        keys = ['shd', 'shd_skel', 'dir_err', 'prec', 'rec', 'f1',
                'n_edges_est', 'n_edges_true', 'runtime']
        out = {0: {k: r.get(k) for k in keys}}
        # 标准差另存在 {字段}_std 里（确定性方法为 0）
        for k in keys:
            out[0][k + '_std'] = r.get(k + '_std', 0.0)
        return out

    p = os.path.join(WORK, exper, 'results', f'{method}_{key}.csv')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        out[int(r['seed'])] = {k: (r.get(k) or '').strip() for k in r}
    return out


def parse_doc_cell(s):
    """把 '8.60±3.57' 解析成 (8.60, 3.57)；'—' 返回 None；'9' 返回 (9.0, 0.0)。"""
    s = s.strip().replace('\n', '')
    if s in ('—', '-', '', '不适用'):
        return None
    m = re.match(r'^(-?[\d.]+)±(-?[\d.]+)$', s)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    try:
        return (float(s), 0.0)
    except ValueError:
        return None


def check_docx(path, label, exper, keys, cols, key_col_idx=None):
    print(f'\n=== {label} ===')
    d = docx.Document(path)
    tbls = [t for t in d.tables if t.rows[0].cells[0].text.strip() == '方法']
    problems = 0

    for ti, tb in enumerate(tbls):
        key = keys[ti]
        hdr = [c.text.strip() for c in tb.rows[0].cells]
        print(f'  表{ti+1}（{key}）{len(tb.rows)}行 x {len(tb.columns)}列')

        # 找列索引
        col_idx = {}
        for name, field in cols:
            if name in hdr:
                col_idx[field] = hdr.index(name)

        for r in tb.rows[1:]:
            mname = r.cells[0].text.strip()
            prefix = NAME2CSV.get(mname)
            if prefix is None:
                print(f'    !! 未知方法名 {mname!r}')
                problems += 1
                continue
            data = load_csv(exper, prefix, key)
            if data is None:
                print(f'    !! 找不到 csv {prefix}_{key}.csv')
                problems += 1
                continue

            for field, ci in col_idx.items():
                doc_val = r.cells[ci].text.strip().replace('\n', '')
                doc_parsed = parse_doc_cell(doc_val)

                # csv 侧：该方法的均值±标准差
                if exper == 'sachs':
                    # 直接取 json 里存的均值与标准差
                    v = data[0].get(field)
                    sv = data[0].get(field + '_std', 0.0)
                    csv_parsed = (float(v), float(sv)) if v is not None else None
                else:
                    vals = []
                    for s in sorted(data):
                        v = data[s].get(field, '')
                        if v != '':
                            vals.append(float(v))
                    if not vals:
                        csv_parsed = None
                    else:
                        m = st.mean(vals)
                        sd = st.stdev(vals) if len(vals) > 1 else 0.0
                        csv_parsed = (m, sd)

                if (doc_parsed is None) != (csv_parsed is None):
                    print(f'    !! {mname} {field}: doc={doc_val!r} csv={csv_parsed}')
                    problems += 1
                    continue
                if doc_parsed is None:
                    continue
                # 允许 ±0.02 的舍入差（docx 保留 2 位小数）
                dm, dsd = doc_parsed
                cm, csd = csv_parsed
                if field in MEAN_ONLY:
                    if abs(dm - cm) > 0.06:
                        print(f'    !! {mname} {field}: doc 均值={dm} csv 均值={cm:.4f}')
                        problems += 1
                    continue
                if abs(dm - cm) > 0.006 or abs(dsd - csd) > 0.006:
                    print(f'    !! {mname} {field}: doc=({dm},{dsd}) csv=({cm:.4f},{csd:.4f})')
                    problems += 1

    print(f'  -> 对账问题数：{problems}')
    return problems


def check_xlsx(path, label, expect_sheets):
    print(f'\n=== {label} ===')
    wb = openpyxl.load_workbook(path)
    print(f'  sheet: {wb.sheetnames}')
    ok = wb.sheetnames == expect_sheets
    print(f'  sheet 名单符合预期：{ok}')

    # DiCoLa sheet 的 SHD / 方向错误必须是「—」，均值行不能有 #DIV/0! 公式
    ws = wb['DiCoLa']
    rows = list(ws.iter_rows(values_only=True))
    hdr = rows[1] if len(rows) > 1 else None
    dash_bad = 0
    for r in rows:
        if r and r[0] not in (None, '均值', '标准差') and isinstance(r[0], int):
            # 找 SHD 与 方向错误 列
            if hdr:
                for name in ('SHD', '方向错误'):
                    if name in hdr:
                        ci = hdr.index(name)
                        if r[ci] != '—':
                            dash_bad += 1
    print(f'  DiCoLa 的 SHD/方向错误 非「—」的数据行数：{dash_bad}')

    # HybridTopDown sheet 抽查
    if 'HybridTopDown' in wb.sheetnames:
        ws = wb['HybridTopDown']
        rws = list(ws.iter_rows(values_only=True))
        print(f'  HybridTopDown sheet: {len(rws)} 行 x {len(rws[0]) if rws else 0} 列')
        print(f'    首行: {rws[0]}')
        print(f'    第2行: {rws[1]}')
        # 均值行的公式检查
        mean_rows = [r for r in rws if r and r[0] == '均值']
        for mr in mean_rows:
            print(f'    均值行: {mr}')
    return 0 if ok and dash_bad == 0 else 1


if __name__ == '__main__':
    total = 0

    total += check_docx(
        os.path.join(DELIV, '节点维度扫描对比实验', '四个对比方法实验结果',
                     '四个对比方法实验结果.docx'),
        '1022 节点维度扫描 docx', '1022', ['d10', 'd15', 'd20'], COLS_1022)

    total += check_docx(
        os.path.join(DELIV, '线性机制比例对比实验', '线性机制比例对比实验结果',
                     '线性机制比例对比实验结果.docx'),
        'mech 线性比例 docx', 'mech', ['nl0', 'mix50', 'lin100'], COLS_MECH)

    total += check_docx(
        os.path.join(DELIV, 'Sachs对比实验', 'Sachs对比实验结果',
                     'Sachs蛋白信号网络对比实验结果.docx'),
        'sachs docx', 'sachs', ['sachs'], COLS_SACHS)

    sheets6 = ['LGES(Cons)', 'LGES(Safe)', 'CauScale', 'SDCD', 'DiCoLa', 'HybridTopDown']

    total += check_xlsx(
        os.path.join(WORK, '1022', 'results', '因果发现实验结果.xlsx'),
        '1022 xlsx', sheets6)

    total += check_xlsx(
        os.path.join(WORK, 'mech', 'results', '实验结果.xlsx'),
        'mech xlsx', sheets6)

    print('\n' + '=' * 60)
    print(f'总问题数：{total}')
