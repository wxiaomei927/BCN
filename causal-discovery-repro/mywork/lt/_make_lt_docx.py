"""
_make_lt_docx.py —— 生成 light tunnel 的数据集说明 docx

按对外交付口径编写：本目录是要发给合作者的数据接口包，
文档只交代「有什么文件、数据怎么读、真值怎么取、评测怎么接」，
排查过程与实测细节记在工作笔记，不写进交付文档。

用法：
    python _make_lt_docx.py
    生成 mywork/lt/数据集说明.docx，再由 _sync_lt_delivery.py 同步到交付目录
    （交付目录里的文件名为 light tunnel数据集说明.docx）。
"""

import os

import docx
from docx.shared import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '数据集说明.docx')


def add_code(doc, text):
    """加一个代码块段落（等宽字体、浅灰底）。"""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    run.font.name = 'Consolas'
    run.font.size = Pt(9)
    return p


def main():
    doc = docx.Document()

    doc.add_heading('light tunnel数据集说明', level=1)

    # 一、文件说明
    doc.add_heading('一、文件说明', level=1)
    doc.add_paragraph(
        '本目录共七个文件：四个脚本、两个数据文件以及本说明。'
        '四个脚本互相独立，均只依赖 numpy 与 pandas。'
        '本目录只提供数据、真值图与统一评测口径，五个对比方法的实现不在本目录内。')
    t = doc.add_table(rows=8, cols=2)
    t.style = 'Table Grid'
    rows = [
        ('文件名', '用途'),
        ('uniform_reference.csv',
         '官方参考实验原始观测数据，10000 行 × 46 列；本实验从中抽取 3000 行并取 20 个变量'),
        ('load_lt.py',
         '数据与真值图加载；load_lt(n_rows=3000, seed=0) 返回数据矩阵 X、39 边真值图 W_dag '
         '与等价类代表 W_mec，内部完成抽样、标准化与子图提取'),
        ('ground_truth_lt.py',
         '官方包 ground_truth/main.py 的副本（MIT 许可），定义 38 变量 57 边的标准配置因果图，'
         '供逐条核对真值边'),
        ('evaluate.py',
         'DAG / CPDAG 输出的统一评测；shd_and_prf(est, W_mec) 给出 SHD、骨架SHD、方向错、'
         '精确率、召回率、F1'),
        ('evaluate_pag.py',
         'DiCoLa 的 PAG 输出专用评测；skeleton_prf 只给骨架类指标，不计算 SHD 与方向错'),
        ('lt_mec.npy',
         '20×20 真值等价类代表，须随包保留；备用重算路径端点编码不同，结果不一致'),
        ('light tunnel数据集说明.docx', '本说明'),
    ]
    for i, (a, b) in enumerate(rows):
        t.rows[i].cells[0].text = a
        t.rows[i].cells[1].text = b

    # 二、数据集设置
    doc.add_heading('二、数据集设置', level=1)
    doc.add_paragraph(
        '本实验使用 Causal Chamber 的 light tunnel（光隧道）参考实验数据。'
        'Causal Chamber 是 Gamella、Peters 与 Bühlmann 提出的物理实验测试平台，'
        '用计算机控制的光隧道产生受控的真实测量数据；'
        '其真值因果关系由马吕斯定律等物理定律决定，并经作者的随机干预实验验证。'
        '论文：Juan L. Gamella, Jonas Peters, and Peter Bühlmann. 2025. '
        'Causal chambers as a real-world physical testbed for AI methodology. '
        'Nature Machine Intelligence 7, 1, 107–118. '
        'doi:10.1038/s42256-024-00964-x.')
    doc.add_paragraph(
        '数据取自 lt_interventions_standard_v1.zip 中的 uniform_reference.csv，'
        '为独立采样全部可操纵变量后各采集一次测量的一万行纯观测数据，不含干预；'
        '许可为 CC BY 4.0，亦可通过 pip install causalchamber 取得。'
        '下载地址：https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/'
        'lt_interventions_standard_v1.zip，'
        '文件 md5 为 476664d024f88e8b7640998bb5e9ee33，已与官方 README 核对。')

    doc.add_heading('2.1 变量', level=2)
    doc.add_paragraph(
        '官方 light tunnel 标准配置共 38 个变量、57 条边。'
        '本实验取其中 20 个变量的子图，与论文因果发现案例（任务 a1）所用的变量集合一致。'
        '变量顺序如下表所示，全部分析均保持该顺序不变。')
    t2 = doc.add_table(rows=21, cols=3)
    t2.style = 'Table Grid'
    hdr = ('列序', '变量名', '含义')
    t2.rows[0].cells[0].text = hdr[0]
    t2.rows[0].cells[1].text = hdr[1]
    t2.rows[0].cells[2].text = hdr[2]
    var_rows = [
        ('1', 'red', '光源红色通道亮度设定'),
        ('2', 'green', '光源绿色通道亮度设定'),
        ('3', 'blue', '光源蓝色通道亮度设定'),
        ('4', 'current', '光路电流'),
        ('5', 'ir_1', '第一处传感器红外光强读数'),
        ('6', 'ir_2', '第二处传感器红外光强读数'),
        ('7', 'ir_3', '第三处传感器红外光强读数'),
        ('8', 'vis_1', '第一处传感器可见光强读数'),
        ('9', 'vis_2', '第二处传感器可见光强读数'),
        ('10', 'vis_3', '第三处传感器可见光强读数'),
        ('11', 'pol_1', '第一片偏振片转角（度）'),
        ('12', 'pol_2', '第二片偏振片转角（度）'),
        ('13', 'angle_1', '第一片偏振片转角的电压编码（传感器读数）'),
        ('14', 'angle_2', '第二片偏振片转角的电压编码（传感器读数）'),
        ('15', 'l_11', '第一处传感器上方红外补光灯亮度'),
        ('16', 'l_12', '第一处传感器上方可见光补光灯亮度'),
        ('17', 'l_21', '第二处传感器上方红外补光灯亮度'),
        ('18', 'l_22', '第二处传感器上方可见光补光灯亮度'),
        ('19', 'l_31', '第三处传感器上方红外补光灯亮度'),
        ('20', 'l_32', '第三处传感器上方可见光补光灯亮度'),
    ]
    for i, (a, b, c) in enumerate(var_rows, start=1):
        t2.rows[i].cells[0].text = a
        t2.rows[i].cells[1].text = b
        t2.rows[i].cells[2].text = c

    doc.add_heading('2.2 真值图', level=2)
    doc.add_paragraph(
        '真值图取自 causalchamber 官方包 ground_truth/main.py 中定义的'
        'light tunnel 标准配置因果图，随本目录保存为 ground_truth_lt.py，供逐条核对。'
        '官方定义为 38 变量 57 边，本实验的 20 变量子图对应其中 39 条边，'
        '由 load_lt.py 按变量名自动取出并断言边数为 39，不手工抄写。')
    doc.add_paragraph(
        '观测数据只能识别马尔可夫等价类，故评测以真值图的等价类代表（CPDAG）W_mec 为真值。'
        '该等价类中 39 条边有 37 条可定向、2 条保持无向，方向类指标因此具有判别意义。')

    doc.add_heading('2.3 数据预处理', level=2)
    doc.add_paragraph(
        '按固定随机种子 0 从 10000 行观测数据中随机抽取 3000 行，'
        '随后对每个变量作零均值单位方差标准化。'
        '调用时须显式指定 n_rows=3000、seed=0；'
        'load_lt() 的 n_rows 默认为 None，不传参数会返回全量 10000 行，与本实验口径不符。')

    # 三、如何运行
    doc.add_heading('三、如何运行', level=1)
    doc.add_paragraph('读取数据与真值图：')
    add_code(doc, 'from load_lt import load_lt\n'
                  'X, W_dag, W_mec = load_lt(n_rows=3000, seed=0)')
    doc.add_paragraph(
        '返回值 X 为数据矩阵，形状 3000×20，每行一个样本、每列一个变量；'
        'W_dag 为 39 条边的有向无环真值图；'
        'W_mec 为其等价类代表，评测时以 W_mec 作为真值。')
    doc.add_paragraph('将方法的输出接入评测：')
    add_code(doc, 'from evaluate import shd_and_prf\n'
                  'res = shd_and_prf(est, W_mec)')
    doc.add_paragraph(
        '其中 est 为方法输出的邻接矩阵，变量顺序与节点编号需与 W_mec 一致；'
        '评测函数以 W_mec 为真值，返回字典包含以下字段：')
    t3 = doc.add_table(rows=7, cols=2)
    t3.style = 'Table Grid'
    fields = [
        ('字段', '含义'),
        ('shd', '结构汉明距离，等于骨架错边数加方向错边数，越低越好'),
        ('shd_skel', '骨架层错误数，即漏边与多边之和'),
        ('dir_err', '方向错误数，本数据集下有判别意义，取值非零'),
        ('prec', '精确率，即估计出的边里有多少是真边'),
        ('rec', '召回率，即真值边里有多少被估计出来'),
        ('f1', '精确率与召回率的调和平均，衡量骨架恢复质量'),
    ]
    for i, (a, b) in enumerate(fields):
        t3.rows[i].cells[0].text = a
        t3.rows[i].cells[1].text = b

    # 四、DiCoLa 的评测口径
    doc.add_heading('四、DiCoLa 的评测口径', level=1)
    doc.add_paragraph(
        'DiCoLa 输出的是部分祖先图（PAG），边的端点含圆头标记，'
        '与 evaluate.py 所处理的邻接矩阵编码不同；'
        '且其官方实现只输出合并后的骨架、不做定向。'
        '故评测 DiCoLa 时改用 evaluate_pag.py 中的 skeleton_prf 函数，'
        '只报告骨架SHD、精确率、召回率、F1 与运行时间，'
        '结构汉明距离与方向错两项在结果表中记为「—」，不参与方法间比较。')

    doc.save(OUT)
    print('已写出：', OUT)


if __name__ == '__main__':
    main()
