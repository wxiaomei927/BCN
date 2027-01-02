"""
make_xlsx.py —— 把三个方法的 CSV 结果合并为一个 Excel（3 个 sheet）

每个 sheet：LGES / CauScale / SDCD
表头用中文，末行为均值（用公式计算，非硬编码）。
"""

import csv
import os
import statistics as st
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill

BASE = r'D:\code\causal-discovery-repro\mywork\results'
OUT = os.path.join(BASE, '因果发现三方法实验结果.xlsx')

SHEETS = [
    ('LGES',  'lges.csv'),
    ('CauScale', 'causcale.csv'),
    ('SDCD',  'sdcd.csv'),
]

HEADERS = ['随机种子', 'SHD', '骨架SHD', '方向错误',
           '精确率', '召回率', 'F1', '耗时（秒）']
FIELDS  = ['seed', 'shd', 'shd_skel', 'dir_err',
           'prec', 'rec', 'f1', 'runtime_sec']

THIN = Side(style='thin', color='999999')
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEAD_FILL = PatternFill('solid', fgColor='DCE6F1')
MEAN_FILL = PatternFill('solid', fgColor='F2F2F2')


def load(fname):
    with open(os.path.join(BASE, fname), encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fmt(field, value):
    """按字段类型格式化显示值。"""
    if field in ('seed', 'shd', 'shd_skel', 'dir_err'):
        return int(value)
    if field == 'runtime_sec':
        return round(float(value), 1)
    return round(float(value), 4)


wb = Workbook()
wb.remove(wb.active)

for sheet_name, fname in SHEETS:
    rows = load(fname)
    ws = wb.create_sheet(sheet_name)

    # 表头
    ws.append(HEADERS)
    for c in ws[1]:
        c.font = Font(bold=True, size=11)
        c.fill = HEAD_FILL
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = BORDER

    # 数据行
    for r in rows:
        ws.append([fmt(f, r[f]) for f in FIELDS])

    # 均值行（公式，Excel 打开后自动算）
    n = len(rows)
    first, last = 2, n + 1
    ws.cell(row=n + 2, column=1, value='均值')
    for col in range(2, len(HEADERS) + 1):
        L = ws.cell(row=first, column=col).coordinate
        R = ws.cell(row=last, column=col).coordinate
        c = ws.cell(row=n + 2, column=col,
                    value=f'=AVERAGE({L}:{R})')
        c.number_format = '0.00'
    for c in ws[n + 2]:
        c.font = Font(bold=True)
        c.fill = MEAN_FILL
        c.alignment = Alignment(horizontal='center')
        c.border = BORDER

    # 标准差行
    ws.cell(row=n + 3, column=1, value='标准差')
    for col in range(2, len(HEADERS) + 1):
        L = ws.cell(row=first, column=col).coordinate
        R = ws.cell(row=last, column=col).coordinate
        c = ws.cell(row=n + 3, column=col,
                    value=f'=STDEV({L}:{R})')
        c.number_format = '0.00'
    for c in ws[n + 3]:
        c.alignment = Alignment(horizontal='center')
        c.border = BORDER

    # 列宽
    ws.column_dimensions['A'].width = 12
    for col in 'BCDEFGH':
        ws.column_dimensions[col].width = 11
    ws.freeze_panes = 'B2'

wb.save(OUT)
print(f'已生成：{OUT}')
print(f'sheet 数：{len(wb.sheetnames)}  -> {wb.sheetnames}')
for name, _ in SHEETS:
    ws = wb[name]
    print(f'  {name}: {ws.max_row} 行 x {ws.max_column} 列')