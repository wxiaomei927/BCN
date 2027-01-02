"""
_make_causcale_result_docx.py —— 生成 CauScale 的实验结果 docx。

结构与 light tunnel 那份完全一致（一、实验目的；二、实验设置；
三、评价指标；四、实验结果；五、结论与分析），使四份结果文档风格统一。

表格数据直接读 results/causcale_summary.xlsx，不手抄，避免引入差异。
未在限定时间内完成的配置（LGES 两个变体、CauScale）整行不报，
与 CauScale 论文对慢基线 excluded 的处理同构。

用法：
    python _make_causcale_result_docx.py
"""

import os

import docx
import openpyxl
from docx.shared import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(
    r'D:\论文\中文T1期刊\对比实验及三个数据集说明',
    'CauScale对比实验', '5个对比方法测试结果')
OUT = os.path.join(OUT_DIR, 'CauScale对比实验结果.docx')
# 目标文件被占用时（Word/WPS 打开着）改写到临时路径，成功后再由外部脚本搬过去
OUT_TMP = os.path.join(HERE, 'CauScale对比实验结果_new.docx')

XLSX = os.path.join(HERE, 'results', 'causcale_summary.xlsx')

# 表里保留五个方法共六行，顺序与 Excel 的方法顺序一致、与 Light Tunnel 那份的
# 表格体例一致。LGES 两个变体与 CauScale 未取得结果，指标格填「未完成（超时）」，
# 与 DiCoLa 因指标不适用而填的「—」含义不同，不会混淆。
NOT_FINISHED = {
    'LGES (ConservativeInsert)': '未完成（超时）',
    'LGES (SafeInsert)': '未完成（超时）',
    'CauScale': '未完成（超时）',
}

# 表格的行顺序：Excel 的汇总表只含有结果的三个方法，这里按固定顺序补全六行。
ROW_ORDER = [
    'LGES (ConservativeInsert)',
    'LGES (SafeInsert)',
    'CauScale',
    'SDCD',
    'DiCoLa',
    'Hybrid Top-Down',
]

# 文档表格里的方法名，与 Light Tunnel 那份的表格一致，不带会议后缀
DOC_LABEL = {
    'Hybrid Top-Down (NeurIPS 2024)': 'Hybrid Top-Down',
}

# 汇总表里要取进文档表格的列，按表头名匹配而非硬编码列号，
# 免得汇总表调整列序后取错值。真值边数一列不进文档表格，
# 它是每张图的固定值、不是测出来的量，已在正文交代。
DOC_COLS = ['SHD', '骨架SHD', '方向错误', '精确率', '召回率', 'F1',
            '预测边数', '耗时（秒）']


def read_table():
    """从 Excel 的汇总表读出表格内容，避免手抄引入差异。"""
    wb = openpyxl.load_workbook(XLSX)
    ws = wb['汇总']

    # 先按表头名定位列号
    head_row = 3
    col_of = {}
    for c in range(1, ws.max_column + 1):
        h = ws.cell(row=head_row, column=c).value
        if h:
            col_of[str(h).strip()] = c
    missing = [h for h in DOC_COLS if h not in col_of]
    if missing:
        raise KeyError(f'汇总表缺少列：{missing}；现有表头 {list(col_of)}')

    got = {}
    r = head_row + 1
    while ws.cell(row=r, column=1).value:
        label = str(ws.cell(row=r, column=1).value).strip()
        vals = []
        for h in DOC_COLS:
            v = ws.cell(row=r, column=col_of[h]).value
            vals.append('' if v is None else str(v).strip())
        got[label] = tuple(vals)
        r += 1

    rows = []
    for label in ROW_ORDER:
        if label in got:
            rows.append(tuple([DOC_LABEL.get(label, label)] + list(got[label])))
        else:
            mark = NOT_FINISHED.get(label, '未完成（超时）')
            rows.append((DOC_LABEL.get(label, label),) + (mark,) * len(DOC_COLS))
    return rows


def ensure_title_style(doc):
    """新建文档里没有「章标题」样式，补一个与 Light Tunnel 那份一致的。

    那份文档的「章标题」是用户在 WPS 里自定义的段落样式：基于 Heading 1、
    Times New Roman 16 磅。此处按同样的定义新建，使四份结果文档的标题外观一致。
    """
    names = [s.name for s in doc.styles]
    if '章标题' in names:
        return doc.styles['章标题']

    from docx.enum.style import WD_STYLE_TYPE
    st = doc.styles.add_style('章标题', WD_STYLE_TYPE.PARAGRAPH)
    st.base_style = doc.styles['Heading 1']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(16)
    st.quick_style = True
    return st


def main():
    table = read_table()

    doc = docx.Document()
    ensure_title_style(doc)

    p = doc.add_paragraph()
    p.style = doc.styles['章标题']
    p.add_run('CauScale对比实验结果')

    # 一、实验设置
    doc.add_heading('一、实验设置', level=1)
    doc.add_paragraph(
        '数据由CauScale官方生成脚本按其论文合成测试集的linear机制一组设定产出，'
        '为Erdős–Rényi随机DAG，100个变量、期望度4.0即约四百条边，'
        '每图一千行纯观测连续数据，共五张独立图，'
        '五张图的真值边数分别为391、426、403、374和420条。'
        '机制为线性加性噪声形式，各变量取值由其父节点经线性组合加高斯噪声生成，'
        '根节点服从均匀分布。数据作零均值单位方差标准化。'
        '观测数据只能识别马尔可夫等价类，故将真值图转换为等价类代表后统一比较，'
        '五张图的等价类代表中可定向边分别为382、420、387、357和412条，'
        '其余6至17条保持无向。')
    doc.add_paragraph(
        '参与比较的五个方法分别为LGES（NeurIPS 2025，评分式）、'
        'CauScale（ICML 2026，预训练神经因果发现方法）、SDCD（ICML 2024，连续优化法）、'
        'DiCoLa（ICML 2026 oral，约束式）和Hybrid Top-Down（NeurIPS 2024，混合式），'
        '覆盖因果结构发现方法的五个主要类别，均使用作者公开实现。')
    doc.add_paragraph(
        '每个方法在五张独立图上各运行一次，表中数值为五张图上的均值与标准差，'
        '标准差来自图之间不同而非算法重复运行的波动。'
        '单机环境下对每次运行设一小时上限，'
        'LGES两个变体和CauScale在该上限内未完成计算，表中相应格记为“未完成（超时）”。')

    # 二、评价指标
    doc.add_heading('二、评价指标', level=1)
    doc.add_paragraph('（1）结构汉明距离（SHD）：骨架层错误数与方向错误数之和，越低越好。')
    doc.add_paragraph('（2）骨架SHD：漏边与多边之和，反映结构识别能力。')
    doc.add_paragraph(
        '（3）方向错误数：等价类真值中的边绝大部分可定向，'
        '故该值反映方向判别能力；少数边在等价类内不可定向，不计入该项。')
    doc.add_paragraph('（4）精确率、召回率与F1值：均在骨架层面计算。')
    doc.add_paragraph(
        '（5）运行时间：各方法完成一次完整因果发现所需的计算时间，不含模块加载开销，越低越好。')
    doc.add_paragraph(
        '需要特别说明DiCoLa的指标口径。该方法输出的是部分祖先图（PAG），'
        '边的端点除箭头与尾之外还有圆头标记，'
        '用于表达“可能存在未观测到的隐变量”这类无法判定的情形，'
        '与其余方法输出的有向无环图或等价类代表在语义上不同。'
        '且其官方实现只输出合并后的骨架、不做定向，'
        '故结构汉明距离与方向错误对它没有定义，表中记为“—”，'
        '其可比指标为骨架SHD、精确率、召回率、F1和运行时间。')

    # 三、实验结果
    doc.add_heading('三、实验结果', level=1)
    doc.add_paragraph(
        '各方法在CauScale数据集上的运行结果如下表，数值为五张独立图上的均值与标准差。')
    t = doc.add_table(rows=1 + len(table), cols=9)
    t.style = 'Table Grid'
    head = ['方法', 'SHD', '骨架SHD', '方向错误', '精确率', '召回率', 'F1',
            '预测边数', '运行时间\n（秒）']
    for i, h in enumerate(head):
        t.rows[0].cells[i].text = h
    for r, row in enumerate(table, start=1):
        for c, v in enumerate(row):
            t.rows[r].cells[c].text = v

    # 四、结论与分析
    doc.add_heading('四、结论与分析', level=1)
    doc.add_paragraph(
        '三个取得结果的方法在本数据集上均能输出结构，但表现差距明显。'
        'SDCD最优，骨架SHD为319.80±48.80，F1为0.6751±0.0286；'
        'DiCoLa次之，骨架SHD为251.60±32.65，F1为0.5978±0.0439，'
        '其精确率0.8408为三者最高，但召回率0.4645偏低；'
        'Hybrid Top-Down最差，骨架SHD为1259.60±104.38，F1为0.3466±0.0163。')
    doc.add_paragraph(
        'Hybrid Top-Down的失败方式与另两个方法不同。'
        '它输出的边数为1523.20±108.45，是真值边数的近四倍，'
        '召回率0.8275为三者最高，但精确率仅0.2193，'
        '说明它把大量真边都找了出来，同时给出了更多假边，'
        '其边剪枝阶段在本规模的稠密图上未能有效排除错误候选。')
    doc.add_paragraph(
        '本数据集的结构识别难度明显高于此前实验。'
        '空图的SHD等于真值边数，五个图的真值边数在374至426之间，'
        '而SDCD的SHD为537.40±87.06，即已劣于完全不输出边的空图；'
        'Hybrid Top-Down的SHD为1497.00±109.26，差距更大。'
        '五张图真值边数各不相同，也使各方法在不同图上的指标本就存在差异，'
        '这正是表中标准差的来源。')
    doc.add_paragraph(
        '运行时间方面，未取得结果的三个方法则在这一规模上超出了可接受的计算代价，'
        '这一现象与CauScale论文本身的报告一致：'
        '该论文对时间成本过高的基线方法采取整项排除的处理，'
        '并指出非摊销方法在大规模或实时推理场景下计算代价过高。')

    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        doc.save(OUT)
        print('已写出：', OUT)
    except PermissionError:
        doc.save(OUT_TMP)
        print('目标文件被占用，已写到临时文件：', OUT_TMP)


if __name__ == '__main__':
    main()
