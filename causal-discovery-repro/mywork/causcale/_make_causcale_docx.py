"""生成 CauScale 数据集说明 docx。

体例照 LightTunnel 数据集说明：一、文件说明；二、数据集设置；
三、如何运行。表格样式、字号与之一致。

直接写交付路径，同时在工作目录留一份正本便于复验。

2026-11-13 改写：按交付文档的现状重排正文——二节的两段合成一段、
去掉 2.3 数据预处理小节、数字与中文之间不留空格，与交付版逐字一致。
"""

import os

from docx import Document
from docx.shared import Pt

DELIVERY = (r'D:\论文\中文T1期刊\对比实验及三个数据集说明'
            r'\CauScale对比实验\数据集\数据集说明.docx')
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '数据集说明.docx')

FILES = [
    ('文件名', '用途'),
    ('data1.npy至data5.npy',
     '5张独立图的纯观测数据，每张1000行×100 列，float64连续值'),
    ('DAG1.npy至DAG5.npy',
     '5张图各自的有向真值图，100×100的0/1邻接矩阵'),
    ('mec1.npy至mec5.npy',
     '5张真值图的等价类代表，须随包保留；等价类转换依赖第三方实现，不同库编码不一致，重算结果可能不同'),
    ('load_causcale.py',
     '数据与真值图加载，load_causcale(k)返回数据矩阵X、有向真值图W_dag 和等价类代表W_mec'),
    ('evaluate.py',
     'DAG与CPDAG输出的统一评测，shd_and_prf(est, W_mec) 给出SHD、骨架SHD、方向错、精确率、召回率、F1'),
    ('evaluate_pag.py',
     'PAG输出专用评测，skeleton_prf只给骨架类指标，不计算SHD与方向错'),
    ('数据集说明.docx', '本说明'),
]

FIELDS = [
    ('字段', '含义'),
    ('shd', '结构汉明距离，等于骨架错边数加方向错边数，越低越好'),
    ('shd_skel', '骨架层错误数，即漏边与多边之和'),
    ('dir_err', '方向错误数，方法输出与真值方向不一致时计入'),
    ('prec', '精确率，即估计出的边里有多少是真边'),
    ('rec', '召回率，即真值边里有多少被估计出来'),
    ('f1', '精确率与召回率的调和平均，衡量骨架恢复质量'),
]


def build():
    doc = Document()
    doc.styles['Normal'].font.size = Pt(12)
    doc.styles['Heading 1'].font.size = Pt(16)
    doc.styles['Heading 2'].font.size = Pt(14)

    def para(text, style=None):
        p = doc.add_paragraph(style=style)
        p.add_run(text)
        return p

    def table(rows, grid=True):
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        if grid:
            t.style = 'Table Grid'
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                t.rows[i].cells[j].text = val
        return t

    doc.add_heading('CauScale数据集说明', level=1)

    doc.add_heading('一、文件说明', level=1)
    para('本目录共十九个文件，包括三个脚本、十五个数据文件以及本说明。'
         '三个脚本互相独立，均只依赖 numpy。本目录只提供数据、真值图与统一评测口径，'
         '五个对比方法的实现不在本目录内。')
    table(FILES)

    doc.add_heading('二、数据集设置', level=1)
    para('数据由CauScale官方生成脚本按论文合成测试集的linear机制一组设定产出。'
         '生成设定为Erdős–Rényi随机DAG，100个变量，期望度4.0约400条边，'
         '每张图1000行纯观测连续数据，5张独立图。'
         '机制为X_i = Σ w_ij·PA_i + N_i，权重取自Uniform(0.25, 1)并随机取正负，'
         '根节点服从Uniform(-1, 1)，噪声为variable_gaussian，噪声系数0.4。'
         '数据为float64连续值。')
    para('数据生成脚本来源：https://github.com/OpenCausaLab/CauScale。')

    doc.add_heading('2.1 变量与图', level=2)
    para('每张图含100个连续变量，按节点编号0至99排列，'
         'data{k}.npy的列序与DAG{k}.npy的行列序一致。'
         '5张图由同一套参数独立随机生成，图结构与边数各不相同。')

    doc.add_heading('2.2 真值图', level=2)
    para('每张图配一份有向真值图DAG{k}.npy，为100×100的0/1邻接矩阵，'
         '1表示行号节点指向列号节点。观测数据只能识别到马尔可夫等价类，'
         '故评测所用真值固化为 mec{k}.npy，两者均由load_causcale.py 自动读取。'
         '5张图的边数依次为391、426、403、374、420条。')

    doc.add_heading('三、如何运行', level=1)
    para('读取数据与真值图：')
    table([['from load_causcale import load_causcale\n\n'
            'for k in range(1, 6):\n'
            '    X, W_dag, W_mec = load_causcale(k)']], grid=False)
    para('返回值X为1000×100的数据矩阵，每行一个样本、每列一个变量。'
         'W_dag为有向真值图。W_mec为其等价类代表，评测时以W_mec作为真值。'
         '5张图是5份独立采样的不同数据，每个方法在每张图上各运行一次，'
         '最终报告5张图上的均值与标准差。')

    para('将方法的输出接入评测：')
    table([['from evaluate import shd_and_prf\n\n'
            'res = shd_and_prf(est, W_mec)']], grid=False)
    para('其中est为方法输出的邻接矩阵，变量顺序与节点编号需与W_mec一致。'
         '矩阵中A[i, j]大于0表示i指向j；骨架按非零即边计算，'
         '方向只评价单侧取值大于0的边，无向边不计入方向评价。'
         '评测函数返回字典包含以下字段：')
    table(FIELDS)
    para('若方法输出部分祖先图，改用 evaluate_pag.py 的 skeleton_prf。'
         '该函数只返回骨架类指标，不返回 SHD 与方向错误。')
    # 交付版末尾留一段空段，与文档其余部分保持一致
    doc.add_paragraph()

    os.makedirs(os.path.dirname(DELIVERY), exist_ok=True)
    doc.save(DELIVERY)
    doc.save(WORK)
    print('已生成:', DELIVERY)
    print('工作正本:', WORK)


if __name__ == '__main__':
    build()
