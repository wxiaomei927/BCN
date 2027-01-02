"""
make_xlsx.py —— 把实验结果合并为一个 Excel

结果文件名由 run_batch.py 生成，格式为 {方法}_{数据集}.csv，
本轮三个数据集是 d10 / d20 / d30，所以每个 sheet 读三个 CSV，
sheet 内按数据集分段，最后给每个分段算均值和标准差。

表头用中文，统计量用公式计算（Excel 打开后自动算），非硬编码。
"""

import csv
import os
import statistics as st
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill

BASE = r'D:\code\causal-discovery-repro\mywork\1022\results'
OUT = os.path.join(BASE, '因果发现实验结果.xlsx')

# 每个方法一个 sheet，sheet 内按数据集分段
# lges = LGES (ConservativeInsert)，lges_safe = LGES (SafeInsert)
# 第三项 has_shd：DiCoLa 输出 PAG 且不做定向，SHD 与方向错误对它不适用，
# 这两列填「—」而不是一个假的数字，均值/标准差行也不写公式。
SHEETS = [
    ('LGES(Cons)', 'lges', True),
    ('LGES(Safe)', 'lges_safe', True),
    ('CauScale',      'causcale', True),
    ('SDCD',       'sdcd', True),
    ('DiCoLa',     'dicola', False),
    ('HybridTopDown', 'hybrid', True),
]

DATASETS = ['d10', 'd20', 'd30']

HEADERS = ['随机种子', 'SHD', '骨架SHD', '方向错误',
           '精确率', '召回率', 'F1', '耗时（秒）']
FIELDS  = ['seed', 'shd', 'shd_skel', 'dir_err',
           'prec', 'rec', 'f1', 'runtime_sec']

NOTE = ('注：DiCoLa 输出 PAG（端点含圆头），且官方实现只输出骨架、不做定向，'
        '故 SHD 与方向错误对它没有定义，表中记为「—」；'
        '其可比指标为骨架SHD、精确率、召回率、F1 与运行时间。'
        'Hybrid Top-Down 输出 DAG，各项指标均可与表内其余方法直接比较。')

THIN = Side(style='thin', color='999999')
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEAD_FILL = PatternFill('solid', fgColor='DCE6F1')
MEAN_FILL = PatternFill('solid', fgColor='F2F2F2')


def load(fname):
    """读一个 {方法}_{数据集}.csv，文件不存在就跳过。"""
    path = os.path.join(BASE, fname)
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fmt(field, value):
    """按字段类型格式化显示值。空值（DiCoLa 的 SHD / 方向错误）显示为「—」。"""
    if value is None or str(value).strip() == '':
        return '—'
    if field in ('seed', 'shd', 'shd_skel', 'dir_err'):
        return int(float(value))
    if field == 'runtime_sec':
        return round(float(value), 3)
    return round(float(value), 4)


def style_header(ws, row):
    for c in ws[row]:
        c.font = Font(bold=True, size=11)
        c.fill = HEAD_FILL
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = BORDER


wb = Workbook()
wb.remove(wb.active)

for sheet_name, prefix, has_shd in SHEETS:
    ws = wb.create_sheet(sheet_name)

    for ds in DATASETS:
        rows = load(f'{prefix}_{ds}.csv')
        if not rows:
            continue

        # 每段自带标题行和表头行
        ws.append([f'节点维度 {ds[1:]}'] + [''] * (len(HEADERS) - 1))
        style_header(ws, ws.max_row)

        ws.append(HEADERS)
        style_header(ws, ws.max_row)

        start = ws.max_row + 1
        for r in rows:
            ws.append([fmt(f, r[f]) for f in FIELDS])
        end = ws.max_row

        # 该分段的均值行
        ws.cell(row=ws.max_row + 1, column=1, value='均值')
        for col in range(2, len(HEADERS) + 1):
            field = FIELDS[col - 1]
            if not has_shd and field in ('shd', 'dir_err'):
                # 该指标对 DiCoLa 不适用，写「—」而不是 AVERAGE 公式
                # （公式对一整列文本求平均会得到 #DIV/0!）
                ws.cell(row=ws.max_row, column=col, value='—')
                continue
            L = ws.cell(row=start, column=col).coordinate
            R = ws.cell(row=end, column=col).coordinate
            ws.cell(row=ws.max_row, column=col,
                    value=f'=AVERAGE({L}:{R})').number_format = (
                        '0.000' if field == 'runtime_sec' else '0.00')
        for c in ws[ws.max_row]:
            c.font = Font(bold=True)
            c.fill = MEAN_FILL
            c.alignment = Alignment(horizontal='center')
            c.border = BORDER

        # 该分段的標準差行
        ws.cell(row=ws.max_row + 1, column=1, value='标准差')
        for col in range(2, len(HEADERS) + 1):
            field = FIELDS[col - 1]
            if not has_shd and field in ('shd', 'dir_err'):
                ws.cell(row=ws.max_row, column=col, value='—')
                continue
            L = ws.cell(row=start, column=col).coordinate
            R = ws.cell(row=end, column=col).coordinate
            ws.cell(row=ws.max_row, column=col,
                    value=f'=STDEV({L}:{R})').number_format = (
                        '0.000' if field == 'runtime_sec' else '0.00')
        for c in ws[ws.max_row]:
            c.alignment = Alignment(horizontal='center')
            c.border = BORDER

        # 段与段之间空一行，便于阅读
        ws.append([])

    # 表注放在整张 sheet 的最后
    ws.append([NOTE])
    ws.cell(row=ws.max_row, column=1).font = Font(size=9, italic=True,
                                                   color='666666')
    ws.cell(row=ws.max_row, column=1).alignment = Alignment(
        wrap_text=True, vertical='top')
    ws.merge_cells(start_row=ws.max_row, start_column=1,
                   end_row=ws.max_row, end_column=len(HEADERS))
    ws.row_dimensions[ws.max_row].height = 30

    ws.column_dimensions['A'].width = 14
    for col in 'BCDEFGH':
        ws.column_dimensions[col].width = 11

wb.save(OUT)
print(f'已生成：{OUT}')
print(f'sheet 数：{len(wb.sheetnames)}  -> {wb.sheetnames}')
for name, _, _ in SHEETS:
    print(f'  {name}: {wb[name].max_row} 行 x {wb[name].max_column} 列')