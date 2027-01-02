"""
_make_causcale_xlsx.py —— 生成 CauScale 实验结果的 Excel。

体例照节点维度扫描那份「实验结果.xlsx」：每个方法一个 sheet，
逐次列出每张独立图的结果，再用 Excel 公式（AVERAGE / STDEV）算均值与标准差。
末尾再附一张汇总表，列出全部六个配置（含未完成的三个）供写论文时直接引用。

与节点维度那份的差别有两处，都是数据性质决定的：
1. 逐次结果的行标签是「图编号」而非「随机种子」——这里每次运行对应一张
   不同的随机图，不是同一张图换种子；表中标准差来自图之间不同。
2. LGES 两个变体与 CauScale 在单机环境下一小时上限内未完成，其 sheet 保留
   并逐格写明「未完成（超时）」，均值行同样写明，不留空也不填 0。

必须用装了 openpyxl 的解释器跑（系统 python 或 Anaconda），
D:\\code\\envs\\* 下五个环境都没装 openpyxl。
"""

import os
import csv
import json

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')

# sheet 名与节点维度那份一致
METHOD_ORDER = [
    ('lges', 'LGES(Cons)'),
    ('lges_safe', 'LGES(Safe)'),
    ('causcale', 'CauScale'),
    ('sdcd', 'SDCD'),
    ('dicola', 'DiCoLa'),
    ('hybrid', 'HybridTopDown'),
]

# 汇总表里的方法名，与结果 docx 表格一致
LABEL = {
    'lges': 'LGES (ConservativeInsert)',
    'lges_safe': 'LGES (SafeInsert)',
    'causcale': 'CauScale',
    'sdcd': 'SDCD',
    'dicola': 'DiCoLa',
    'hybrid': 'Hybrid Top-Down',
}

# 逐次表的列：与节点维度那份一致，另加真值边数一列便于核对
HEAD = ['图编号', 'SHD', '骨架SHD', '方向错误', '精确率', '召回率', 'F1',
        '预测边数', '真值边数', '耗时（秒）']
KEYS = ['shd', 'shd_skel', 'dir_err', 'prec', 'rec', 'f1',
        'n_edges_est', 'n_edges_true', 'runtime']
NCOL = len(HEAD)

# 真值边数所在的列号（表头第 9 列，即 Excel 的 I 列）
TRUE_EDGES_COL = HEAD.index('真值边数') + 1

N_GRAPHS = 5

# 未完成时的记法：逐次行、均值行、标准差行统一用它
NF = '未完成（超时）'
# PAG 输出下不适用（SHD 与方向错误）
NA = '—'

# 口径说明（交付版汇总表未在表内附此段，说明保留在此处备查）：
#   数据：CauScale 官方生成脚本按论文合成测试集 linear 机制一组设定产出，
#   ER 随机 DAG，100 个变量、期望度 4.0（约 400 条边）、每图 1000 行纯观测连续数据，
#   共 5 张独立图（真值边数 391、426、403、374、420）；数据经零均值单位方差标准化；
#   真值为各图完整有向 DAG 的 MEC，等价类中多数边可定向，方向指标有判别意义；
#   每个方法在 5 张独立图上各运行一次，表中为 5 张图的均值±标准差，
#   标准差来自图之间不同而非算法重复运行；
#   单机环境下对每次运行设 1 小时上限，LGES 两个变体与 CauScale 在该上限内未完成，
#   汇总表中记为「未完成（超时）」，不另设逐次表；
#   DiCoLa 输出 PAG（端点含圆头）且官方实现只输出骨架、不做定向，
#   故 SHD 与方向错对它不适用，表中记为「—」。
#   两种记号含义不同：「未完成（超时）」是没算出来，「—」是该指标不适用。


def load_runs():
    """读全部逐次结果，返回 {method: {graph: record}}。"""
    out = {}
    for m, _ in METHOD_ORDER:
        runs = {}
        for k in range(1, N_GRAPHS + 1):
            p = os.path.join(RESULTS, f'{m}_g{k}.json')
            if not os.path.exists(p):
                continue
            with open(p, encoding='utf-8') as f:
                runs[k] = json.load(f)
        out[m] = runs
    return out


def write_workbook(runs):
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill
    except ImportError:
        print('未安装 openpyxl，跳过 Excel 生成。')
        return None

    path = os.path.join(RESULTS, 'causcale_summary.xlsx')
    wb = openpyxl.Workbook()

    head_fill = PatternFill('solid', fgColor='DCE6F1')
    mean_fill = PatternFill('solid', fgColor='F2F2F2')

    for m, sheet_name in METHOD_ORDER:
        data = runs.get(m, {})
        got = len(data)
        # 未取得结果的方法不单独建 sheet，其状态在末尾汇总表里统一交代
        if got == 0:
            continue

        ws = wb.create_sheet(sheet_name)

        # 顶部标题行，说明本 sheet 的口径
        ws.cell(row=1, column=1,
                value=f'CauScale 100 变量 × 1000 行，{N_GRAPHS} 张独立 ER 图'
                      f'（真值边数 391、426、403、374、420）')
        for c in range(1, NCOL + 1):
            cell = ws.cell(row=1, column=c)
            cell.fill = head_fill
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='center', vertical='center')
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=NCOL)

        for i, h in enumerate(HEAD, start=1):
            cell = ws.cell(row=2, column=i, value=h)
            cell.fill = head_fill
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='center', vertical='center',
                                       wrap_text=True)

        first = 3
        last = first + N_GRAPHS - 1
        # 哪些列在逐次行是「—」（PAG 口径下不适用），这些列的均值与标准差
        # 行也直接写「—」，不用 AVERAGE/STDEV 公式（照节点维度那份的做法）
        na_cols = set()
        for k in range(1, N_GRAPHS + 1):
            rec = data.get(k)
            if rec is None:
                continue
            for i, key in enumerate(KEYS, start=2):
                if key not in rec:
                    na_cols.add(i)

        for k in range(1, N_GRAPHS + 1):
            r = first + k - 1
            rec = data.get(k)
            ws.cell(row=r, column=1, value=k)
            if rec is None:
                for i in range(2, NCOL + 1):
                    ws.cell(row=r, column=i, value=NF)
                continue
            for i, key in enumerate(KEYS, start=2):
                v = rec.get(key)
                if v is None:
                    # PAG 口径下不适用
                    ws.cell(row=r, column=i, value=NA)
                elif key in ('prec', 'rec', 'f1'):
                    ws.cell(row=r, column=i, value=round(float(v), 4))
                elif key == 'runtime':
                    # 保留原始精度，避免与均值公式的手算结果出现舍入差
                    ws.cell(row=r, column=i, value=float(v))
                else:
                    ws.cell(row=r, column=i, value=v)

        # 均值行、标准差行：用 Excel 公式，读者可自行核对
        mean_row = last + 1
        std_row = last + 2
        ws.cell(row=mean_row, column=1, value='均值')
        ws.cell(row=std_row, column=1, value='标准差')
        for i in range(2, NCOL + 1):
            col = chr(64 + i)
            if i in na_cols:
                # 该指标对 PAG 输出不适用，逐次行为「—」，此处同样写「—」
                ws.cell(row=mean_row, column=i, value=NA)
                ws.cell(row=std_row, column=i, value=NA)
            elif i == TRUE_EDGES_COL:
                # 真值边数是每张图的固定值，不是测出来的量，5 张图各不相同，
                # 取均值反而误导；此处只列出各图实际值，不做统计
                ws.cell(row=mean_row, column=i, value='—')
                ws.cell(row=std_row, column=i, value='—')
            else:
                ws.cell(row=mean_row, column=i,
                        value=f'=AVERAGE({col}{first}:{col}{last})')
                ws.cell(row=std_row, column=i,
                        value=f'=STDEV({col}{first}:{col}{last})')
        for r in (mean_row, std_row):
            for c in range(1, NCOL + 1):
                cell = ws.cell(row=r, column=c)
                cell.alignment = Alignment(horizontal='center')
                if r == mean_row:
                    cell.fill = mean_fill
                    cell.font = Font(bold=True)

        ws.column_dimensions['A'].width = 14
        for i in range(2, NCOL + 1):
            ws.column_dimensions[chr(64 + i)].width = 13

    # 汇总表放最后。表头在第 2 行，第 1 行留空。
    ws = wb.create_sheet('汇总')

    head = ['方法', '图数'] + [h for h in HEAD[1:]]
    ws.append([])
    ws.append(head)
    for c in ws[2]:
        c.font = Font(bold=True)
        c.fill = head_fill
        c.alignment = Alignment(horizontal='center', vertical='center',
                               wrap_text=True)

    for m, _ in METHOD_ORDER:
        data = runs.get(m, {})
        got = len(data)
        row = [LABEL[m], got]
        for key in KEYS:
            vals = [data[k][key] for k in data if key in data[k]]
            if not vals:
                row.append(NF if got == 0 else NA)
            elif key == 'n_edges_true':
                # 真值边数是每张图的固定值，5 张图各不相同，列出即可不取均值
                row.append('、'.join(str(int(v)) for v in vals))
            else:
                mean = sum(vals) / len(vals)
                if len(vals) == 1:
                    row.append(f'{mean:.4f}'.rstrip('0').rstrip('.'))
                else:
                    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                    row.append(f'{mean:.4f}±{var ** 0.5:.4f}')
        ws.append(row)
        for c in ws[ws.max_row]:
            if c.column > 1:
                c.alignment = Alignment(horizontal='center')

    ws.column_dimensions['A'].width = 28
    ws.column_dimensions['B'].width = 9
    for i in range(3, NCOL + 2):
        ws.column_dimensions[chr(64 + i)].width = 15

    # 首个默认 sheet 是汇总表，移到末尾。偏移量按实际 sheet 数算，
    # 不能用方法总数——未取得结果的方法不建 sheet。
    del wb['Sheet']
    wb.move_sheet('汇总', offset=len(wb.sheetnames) - 1)
    wb.save(path)
    return path


def main():
    runs = load_runs()
    print('=' * 96)
    print('CauScale 100 变量 x 1000 行，5 张独立 ER 图')
    print('=' * 96)
    head = ['方法', '图数', 'SHD', '骨架SHD', '方向错', '精确率', '召回率',
            'F1', '预测边数', '真值边数', '时间(s)']
    widths = [26, 5, 15, 15, 6, 13, 13, 13, 13, 13, 13]
    print(''.join(str(h).ljust(w) for h, w in zip(head, widths)))
    for m, _ in METHOD_ORDER:
        data = runs.get(m, {})
        got = len(data)
        cells = [LABEL[m], got]
        for key in KEYS:
            vals = [data[k][key] for k in data if key in data[k]]
            if not vals:
                cells.append(NF if got == 0 else NA)
            elif key == 'n_edges_true':
                cells.append('、'.join(str(int(v)) for v in vals))
            else:
                mean = sum(vals) / len(vals)
                if len(vals) == 1:
                    cells.append(f'{mean:.4f}'.rstrip('0').rstrip('.'))
                else:
                    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                    cells.append(f'{mean:.4f}±{var ** 0.5:.4f}')
        print(''.join(str(v).ljust(w) for v, w in zip(cells, widths)))

    print()
    print('说明：')
    print('  1. 每个方法在 5 张独立图上各运行一次，表中为 5 图均值±标准差；'
          '标准差来自图之间不同，不是算法重复运行的波动。')
    print('  2. 5 张图真值边数分别为 391、426、403、374、420，'
          '故各项指标在不同图上本就不同。')
    print('  3. 单机环境下对每次运行设 1 小时上限；'
          'LGES 两个变体与 CauScale 在该上限内未完成，记为「未完成（超时）」。')
    print('  4. 空图的 SHD 等于真值边数（约 400），'
          '故 SHD 数值需与预测边数、精确率一起看。')
    print('  5. DiCoLa 输出 PAG 且官方实现只输出骨架、不做定向，'
          'SHD 与方向错对它没有定义，记为「—」。')
    print('  6. 逐次明细见 SDCD、DiCoLa、HybridTopDown 三个 sheet；'
          '未完成的格子见 results/causcale_missing.csv。')

    print()
    p = write_workbook(runs)
    if p:
        print('已写出：', p)


if __name__ == '__main__':
    main()
