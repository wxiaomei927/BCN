"""
_sync_lt_delivery.py —— 把 light tunnel 的最新结果同步到交付目录

用法：
    python _sync_lt_delivery.py

背景：结果文档与 Excel 在 WPS 里打开着时无法直接覆盖，
故先写到工作目录的临时文件，本脚本负责搬过去。
若目标仍被占用，会提示先关闭 WPS。
"""

import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(
    r'D:\论文\中文T1期刊\对比实验及三个数据集说明',
    'LightTunnel对比实验')
RES = os.path.join(DST, 'LightTunnel对比实验结果')
DATA = os.path.join(DST, '数据集')

# (源文件, 目标文件)
JOBS = [
    (os.path.join(HERE, 'LightTunnel对比实验结果_new.docx'),
     os.path.join(RES, 'LightTunnel对比实验结果.docx')),
    (os.path.join(HERE, 'results', 'lt_summary.xlsx'),
     os.path.join(RES, 'LightTunnel对比实验结果.xlsx')),
    (os.path.join(HERE, '数据集说明.docx'),
     os.path.join(DATA, 'light tunnel数据集说明.docx')),
    (os.path.join(HERE, 'load_lt.py'), os.path.join(DATA, 'load_lt.py')),
    (os.path.join(HERE, 'ground_truth_lt.py'), os.path.join(DATA, 'ground_truth_lt.py')),
    (os.path.join(HERE, 'lt_mec.npy'), os.path.join(DATA, 'lt_mec.npy')),
]


def main():
    ok = 0
    blocked = []
    for src, dst in JOBS:
        if not os.path.exists(src):
            print('跳过（源不存在）：', src)
            continue
        try:
            shutil.copyfile(src, dst)
            print('已同步：', os.path.basename(dst))
            ok += 1
        except PermissionError:
            blocked.append(dst)
            print('被占用，未同步：', os.path.basename(dst))

    print()
    print('成功 %d / %d' % (ok, len(JOBS)))
    if blocked:
        print('以下文件被占用，请先关闭 WPS 中打开的这些文档再运行本脚本：')
        for b in blocked:
            print('  ', b)


if __name__ == '__main__':
    main()
