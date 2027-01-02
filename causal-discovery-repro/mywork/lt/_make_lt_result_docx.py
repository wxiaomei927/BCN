"""
_make_lt_result_docx.py —— 生成 light tunnel 的实验结果 docx

结构照抄 Sachs 的「Sachs蛋白信号网络对比实验结果.docx」，
使两份真实数据实验文档风格一致。

用法：
    python _make_lt_result_docx.py
"""

import os

import docx
import openpyxl
from docx.shared import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(
    r'D:\论文\中文T1期刊\对比实验及三个数据集说明',
    'LightTunnel对比实验', 'LightTunnel对比实验结果')
OUT = os.path.join(OUT_DIR, 'LightTunnel对比实验结果.docx')
# 目标文件被占用时（Word/WPS 打开着）改写到临时路径，成功后再由外部脚本搬过去
OUT_TMP = os.path.join(HERE, 'LightTunnel对比实验结果_new.docx')

XLSX = os.path.join(HERE, 'results', 'lt_summary.xlsx')

# 表1 的数据直接读自 results/lt_summary.xlsx，不手抄。
# docx 表的 8 列对应 Excel 的：方法 / SHD / 骨架SHD / 方向错 / 精确率 / 召回率 / F1 / 运行时间
# （Excel 还有「运行次数」与「预测边数」两列不在 docx 表内，正文文字里另有说明。）
EXCEL_COLS = [1, 3, 4, 5, 6, 7, 8, 10]


def read_table():
    """从 Excel 读出表格内容，避免手抄引入差异。"""
    wb = openpyxl.load_workbook(XLSX)
    ws = wb.active
    rows = []
    for i in range(6):
        r = 4 + i
        vals = []
        for c in EXCEL_COLS:
            v = ws.cell(row=r, column=c).value
            vals.append('' if v is None else str(v).strip())
        rows.append(tuple(vals))
    return rows


TABLE = None  # 由 main() 从 Excel 读入


def main():
    global TABLE
    TABLE = read_table()
    doc = docx.Document()

    p = doc.add_paragraph()
    p.style = doc.styles['章标题'] if '章标题' in [s.name for s in doc.styles] else doc.styles['Normal']
    p.add_run('Light Tunnel光隧道对比实验结果')

    # 一、实验目的
    doc.add_heading('一、实验目的', level=1)
    doc.add_paragraph(
        '参与比较的五个方法分别为LGES（NeurIPS 2025，评分式）、'
        'CauScale（ICML 2026，预训练神经因果发现方法）、SDCD（ICML 2024，连续优化法）、'
        'DiCoLa（ICML 2026 oral，约束式）和Hybrid Top-Down（NeurIPS 2024，混合式），'
        '覆盖因果结构发现方法的五个主要类别。')
    doc.add_paragraph(
        '所选数据集为Causal Chamber 的 light tunnel光隧道数据。'
        'Causal Chamber 是Gamella、Peters与Bühlmann提出的物理实验测试平台，'
        '用计算机控制的光隧道产生受控的真实测量数据，'
        '其论文于2025年发表在Nature Machine Intelligence上'
        '（Juan L. Gamella, Jonas Peters, and Peter Bühlmann. 2025. '
        'Causal chambers as a real-world physical testbed for AI methodology. '
        'Nature Machine Intelligence 7, 1, 107–118.）。'
        '此数据集的真值因果关系由马吕斯定律等物理定律决定，'
        '并经作者的随机干预实验加以验证，不是从数据反推得到的共识网络。')

    # 二、实验设置
    doc.add_heading('二、实验设置', level=1)
    doc.add_paragraph(
        '数据取自 Causal Chamber 光隧道参考实验的 uniform_reference.csv，为独立采样全部可操纵变量后各采集一次测量的一万行纯观测连续数据。本实验沿用论文因果发现案例（任务 a1）的二十变量子集与三十九条真值边，按固定随机种子 0 抽取三千行，并作零均值单位方差标准化。观测数据只能识别马尔可夫等价类，故将真值图转换为等价类代表后统一比较；其中三十七条边可定向、两条保持无向。')
    doc.add_paragraph(
        '与论文任务 a1 相比，本实验保留其数据文件与二十变量子集，但改用三千行标准化样本；论文仅运行 GES（ges.fit_bic），本实验替换为五个方法，并统一在等价类代表上计算 SHD 等六项指标。')
    doc.add_paragraph(
        '论文为单次运行；本实验中 LGES 与 Hybrid Top-Down 为确定性方法，各运行一次，CauScale、SDCD 与 DiCoLa 各运行十次，表中数值为对应次数下的均值与标准差。')

    # 三、评价指标
    doc.add_heading('三、评价指标', level=1)
    doc.add_paragraph('（1）结构汉明距离（SHD）：骨架层错误数与方向错误数之和，越低越好。')
    doc.add_paragraph('（2）骨架SHD：漏边与多边之和，反映结构识别能力。')
    doc.add_paragraph(
        '（3）方向错误数：等价类真值中的三十九条边有三十七条可定向，'
        '故该值反映方向判别能力，是有判别意义的指标，'
        '与 Sachs 实验中恒为零的情形不同；另有两条边在等价类内不可定向，'
        '不计入该项。')
    doc.add_paragraph('（4）精确率、召回率与F1值：均在骨架层面计算。')
    doc.add_paragraph(
        '（5）运行时间：各方法完成一次完整因果发现所需的计算时间，不含模块加载开销，越低越好。')
    doc.add_paragraph(
        '需要特别说明DiCoLa的指标口径。该方法输出的是部分祖先图（PAG），'
        '边的端点除箭头与尾之外还有圆头标记，'
        '用于表达"可能存在未观测到的隐变量"这类无法判定的情形，'
        '与其余方法输出的有向无环图或等价类代表在语义上不同。'
        '且其官方实现只输出合并后的骨架、不做定向，'
        '故结构汉明距离与方向错误对它没有定义，表中记为"—"，'
        '其可比指标为骨架SHD、精确率、召回率、F1 与运行时间。')
    doc.add_paragraph(
        'Hybrid Top-Down 输出有向无环图，各项指标均可按上述定义直接计算，'
        '与表中其余方法同口径，无需单独说明。')

    # 四、实验结果
    doc.add_heading('四、实验结果', level=1)
    doc.add_paragraph(
        '各方法在 light tunnel 数据集上的运行结果如下表，'
        '数值为对应的运行次数下的均值与标准差。')
    t = doc.add_table(rows=1 + len(TABLE), cols=8)
    t.style = 'Table Grid'
    head = ['方法', 'SHD', '骨架SHD', '方向错误', '精确率', '召回率', 'F1',
            '运行时间\n（秒）']
    for i, h in enumerate(head):
        t.rows[0].cells[i].text = h
    for r, row in enumerate(TABLE, start=1):
        for c, v in enumerate(row):
            t.rows[r].cells[c].text = v
    doc.add_paragraph(
        '表中DiCoLa一行的SHD与方向错误记为"—"，表示该指标对PAG输出不适用，具体原因见第三节。')

    # 五、结论与分析
    doc.add_heading('五、结论与分析', level=1)
    doc.add_paragraph(
        '五个方法在本数据集上均能正常输出结构。以骨架SHD与F1看，SDCD最优，'
        'LGES与Hybrid Top-Down接近，CauScale与DiCoLa明显靠后；'
        '其中CauScale输出边数最多、精确率最低，DiCoLa召回率最低。'
        '运行时间分为两个量级：LGES与DiCoLa在亚秒级，其余三个方法在百秒量级。')
    doc.add_paragraph(
        '方向错误数在本数据集上不再恒为零，四个给出方向判定的方法之间差异明显，'
        'LGES最少、CauScale最多；同时各方法SHD均高于空图基线，'
        '结构识别难度明显高于此前实验。')
    doc.add_paragraph(
        '综合四节实验，五个方法的相对次序随数据集而变：'
        '在此前实验中居前的CauScale在本数据集退到末位，SDCD与Hybrid Top-Down相对上升，'
        '说明各方法的优势依赖数据结构特性。'
        '本数据集补充了近年真实物理测量数据与方向类指标两个此前未覆盖的维度。')

    try:
        doc.save(OUT)
        print('已写出：', OUT)
    except PermissionError:
        doc.save(OUT_TMP)
        print('目标文件被占用，已写到临时文件：', OUT_TMP)


if __name__ == '__main__':
    main()
