"""
lt_candidates.py —— light tunnel 候选子图的设计与筛选

数据：Causal Chamber 的 light tunnel（standard 配置）的参考实验 uniform_reference.csv，
10000 行观测数据。来源与校验见 load_lt.py。

真值图：来自 causalchamber 包的 causalchamber/ground_truth/main.py，
light tunnel standard 配置共 38 变量、57 条边（官方定义，机器可读）。

为什么必须取子图而不是直接用 38 变量全图：
    我们的五个方法里，基于回归剪枝的方法在稠密候选图上会失效——
    实测 bnlearn 的 MAGIC-NIAB（44 节点 66 边）时，CauScale 精确率只有 0.171、
    输出 299 条边（真值 66），单次耗时 460 秒。同一套代码在 Sachs（11 节点）上正常。
    所以新数据集的节点数必须控制在 CauScale 能正常工作的量级。

设计原则：
    1. 只保留「物理量」与「光源设定」两类变量，排除全部 sensor 参数类
       （osr_*/v_c/v_angle_*/diode_*/t_* 共 18 个）——它们在参考实验里取值恒定，
       方差为 0，任何方法都无法从中学习到东西，且会让评分函数的协方差矩阵奇异。
    2. 保留 Malus 定律这条非线性通路（pol_1, pol_2 → ir_3, vis_3），
       这是本数据集相对我们前三个数据集（线性高斯 / 线性-非线性混合 / 蛋白网络）
       的新增价值点。
    3. 保留 red/green/blue 这三个光源通道，它们共同决定各传感器的读数，
       是典型的「多父节点共同原因」结构。
"""

# light tunnel standard 配置中，全部为常量的 sensor 参数类变量。
# 这些变量在参考实验里由实验协议固定，方差为 0，必须排除。
SENSOR_PARAM_VARS = [
    'osr_c', 'v_c', 'osr_angle_1', 'osr_angle_2', 'v_angle_1', 'v_angle_2',
    'diode_ir_1', 'diode_vis_1', 'diode_ir_2', 'diode_vis_2',
    'diode_ir_3', 'diode_vis_3',
    't_ir_1', 't_vis_1', 't_ir_2', 't_vis_2', 't_ir_3', 't_vis_3',
]

# 数据文件里的非物理列（元信息）
META_COLS = ['timestamp', 'config', 'counter', 'flag', 'intervention', 'camera']


def _sub_edges(edges, keep):
    """取两端都在 keep 里的边。"""
    ks = set(keep)
    return [(a, b) for a, b in edges if a in ks and b in ks]


# ----------------------------------------------------------------------
# 候选子图定义
#   名字 -> (变量列表, 说明)
#   变量列表的顺序即邻接矩阵的行/列顺序。
# ----------------------------------------------------------------------

CANDIDATES = {
    # A) 最小闭环：第三传感器通路（Malus 定律）+ 三个光源通道 + 偏振角。
    #    9 节点，是 Malus 非线性最完整的最小呈现。
    'ltA_sensor3': [
        'red', 'green', 'blue',
        'pol_1', 'pol_2',
        'ir_3', 'vis_3',
        'angle_1', 'angle_2',
    ],

    # B) 中等规模：三个传感器位置全留，含 LED 亮度，不含电流与角度。
    #    13 节点，覆盖 red/green/blue -> 全部传感器 + pol -> 第三传感器 + LED -> 传感器。
    'ltB_full_sensor': [
        'red', 'green', 'blue',
        'pol_1', 'pol_2',
        'ir_1', 'vis_1', 'ir_2', 'vis_2', 'ir_3', 'vis_3',
        'l_11', 'l_12',
    ],

    # C) 带电流与 LED 的 16 节点版本：增加 current（光源电流），
    #    current 是 red/green/blue 的共同结果，是「多父 → 单子」的典型结构。
    'ltC_with_current': [
        'red', 'green', 'blue',
        'current',
        'pol_1', 'pol_2',
        'ir_1', 'vis_1', 'ir_2', 'vis_2', 'ir_3', 'vis_3',
        'l_11', 'l_12', 'l_21', 'l_22',
    ],
}


def describe(name, edges):
    """打印候选子图的规模与边列表，供人工核对。"""
    nodes = CANDIDATES[name]
    sub = _sub_edges(edges, nodes)
    print(f'--- {name} ---')
    print(f'  节点 {len(nodes)} 个，边 {len(sub)} 条，'
          f'密度 {len(sub) / (len(nodes) * (len(nodes) - 1) / 2) * 100:.1f}%')
    for a, b in sub:
        print(f'    {a} -> {b}')
    return nodes, sub
