"""
_copy_results_xlsx.py —— 把三份实验结果 xlsx 复制到「新增2个对比方法」目录，
并删掉表内的说明性文字，只留实验结果本身。

说明文字的位置（实测）：
  Sachs：第 1 行是数据说明（合并 A1:J1），第 2 行空行，第 3 行才是表头
  节点维度 / 线性比例：每个 sheet 末尾第 45 行空行、第 46 行是口径注释（合并单元格）

做法：新开工作簿逐格复制（值 + 字体 + 填充 + 边框 + 对齐 + 数字格式），
不直接删行，避免 openpyxl 的 delete_rows 打乱样式与合并区域。
删行只发生在公式下方或无公式的表内，故公式无需改写。
"""

import os
from copy import copy

from openpyxl import Workbook
from openpyxl.utils import get_column_letter

BASE = r'D:\论文\中文T1期刊\对比实验及三个数据集说明'
DST = r'D:\论文\中文T1期刊\新增2个对比方法'

# (源文件, 目标文件名, 要删除的行号集合)
JOBS = [
    (os.path.join(BASE, 'Sachs对比实验', 'Sachs对比实验结果', '实验结果.xlsx'),
     'Sachs对比实验结果.xlsx', {1, 2}),
    (os.path.join(BASE, '节点维度扫描对比实验', '四个对比方法实验结果', '实验结果.xlsx'),
     '节点维度扫描对比实验结果.xlsx', {45, 46}),
    (os.path.join(BASE, '线性机制比例对比实验', '线性机制比例对比实验结果', '实验结果.xlsx'),
     '线性机制比例对比实验结果.xlsx', {45, 46}),
]


def copy_cell(src, dst):
    dst.value = src.value
    if src.has_style:
        dst.font = copy(src.font)
        dst.fill = copy(src.fill)
        dst.border = copy(src.border)
        dst.alignment = copy(src.alignment)
        dst.number_format = src.number_format
        dst.protection = copy(src.protection)


def copy_sheet(src, dst, drop_rows):
    keep = [r for r in range(1, src.max_row + 1) if r not in drop_rows]

    # 列宽
    for key, dim in src.column_dimensions.items():
        if dim.width:
            dst.column_dimensions[key].width = dim.width

    # 行高（跳过被删行），行号按新顺序重排
    new_row = 0
    row_map = {}
    for old_row in keep:
        new_row += 1
        row_map[old_row] = new_row
        dim = src.row_dimensions.get(old_row)
        if dim is not None and dim.height:
            dst.row_dimensions[new_row].height = dim.height

    # 单元格
    for old_row in keep:
        for col in range(1, src.max_column + 1):
            s = src.cell(row=old_row, column=col)
            if s.value is None and not s.has_style:
                continue
            copy_cell(s, dst.cell(row=row_map[old_row], column=col))

    # 合并区域：只保留完全落在保留行内的
    for rng in src.merged_cells.ranges:
        r1, r2 = rng.min_row, rng.max_row
        if r1 in drop_rows or r2 in drop_rows:
            continue
        dst.merge_cells(start_row=row_map[r1], start_column=rng.min_col,
                        end_row=row_map[r2], end_column=rng.max_col)


def main():
    for src_path, out_name, drop_rows in JOBS:
        src_wb = Workbook()
        src_wb = __import__('openpyxl').load_workbook(src_path)

        out_wb = Workbook()
        out_wb.remove(out_wb.active)

        for src_ws in src_wb.worksheets:
            dst_ws = out_wb.create_sheet(title=src_ws.title)
            copy_sheet(src_ws, dst_ws, drop_rows)

        out_path = os.path.join(DST, out_name)
        out_wb.save(out_path)
        print('written:', out_path)


if __name__ == '__main__':
    main()
