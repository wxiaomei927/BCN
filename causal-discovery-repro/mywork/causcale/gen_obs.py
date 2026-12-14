"""按 CauScale 论文合成测试集设定生成 5 张独立图的纯观测数据与真值图。

参数照官方 data-test-synthetic.sh 中 p100 / degree 4.0 / linear 一组，
去掉 --intervention 等干预开关，只调用 generate(False) 产出纯观测数据。

官方 generate_data_continuous.py 的 _initialize_dag() 里写的是
save_dag_cpdag(self.folder, i+1)，但 i 在该函数内未定义、模块顶层也没有，
直接运行会 NameError。这里不改官方文件，只在每轮循环前把 i 注入模块命名空间，
使真值图编号与数据编号一致，其余生成逻辑全部由官方代码完成。

用法：
    D:/code/envs/sdcd/Scripts/python.exe gen_obs.py
    D:/code/envs/sdcd/Scripts/python.exe gen_obs.py --selftest
"""

import argparse
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'official'))

import generate_data_continuous as gdc  # noqa: E402

try:
    import torch
except ImportError:
    torch = None

SEED = 20261109


def build_generator(nodes, points, out_dir):
    return gdc.dataset_generator(
        'linear',          # mechanism
        'uniform',         # initial cause
        'structural',      # intervention type, unused in observational branch
        'uniform',         # struct_interv_distr, unused
        'variable_gaussian',
        0.4,               # noise_coeff
        nodes,
        4.0,               # expected_degree -> about 4 * nodes edges
        points,
        '',                # suffix
        False,             # rescale: official flag is broken, standardize when loading
        True,              # obs_data
        10, 1, 1, 1,       # nb_interventions, nb_observations, min/max_nb_target
        False, False,      # conservative, cover
        False,             # verbose
        '',                # output_folder
        'er',              # dag_type
        out_dir,
    )


def run(nodes, points, n_dag, out_dir):
    np.random.seed(SEED)
    random.seed(SEED)
    if torch is not None:
        torch.manual_seed(SEED)

    gen = build_generator(nodes, points, out_dir)
    folder = gen.folder
    os.makedirs(folder, exist_ok=True)
    print('输出目录:', folder)

    for k in range(n_dag):
        setattr(gdc, 'i', k)   # 补上官方脚本漏掉的模块级 i
        gen.i_dataset = k
        gen.generator = None
        gen.generate(False)
        dag = np.load(os.path.join(folder, f'DAG{k + 1}.npy'))
        data = np.load(os.path.join(folder, f'data{k + 1}.npy'))
        print(f'  图 {k + 1}: DAG {dag.shape} 边数 {int(np.count_nonzero(dag))}, '
              f'数据 {data.shape} {data.dtype}')

    verify(folder, nodes, points, n_dag)


def verify(folder, nodes, points, n_dag):
    assert not any(f.startswith(('data_interv', 'intervention', 'regime'))
                   for f in os.listdir(folder)), '目录里出现了干预数据文件'
    for k in range(1, n_dag + 1):
        dag = np.load(os.path.join(folder, f'DAG{k}.npy'))
        data = np.load(os.path.join(folder, f'data{k}.npy'))
        assert dag.shape == (nodes, nodes), (k, dag.shape)
        assert data.shape == (points, nodes), (k, data.shape)
        assert np.isfinite(data).all(), k
        assert set(np.unique(dag)).issubset({0.0, 1.0}), k
        assert np.trace(dag) == 0, k
    print(f'自检通过：{n_dag} 张图的形状、边数、数值与纯观测口径均正确')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--selftest', action='store_true',
                   help='用 10 变量 100 行 1 张图做链路自检，不生成正式数据')
    a = p.parse_args()

    if a.selftest:
        out = os.path.join(HERE, '_selftest')
        run(10, 100, 1, out)
    else:
        run(100, 1000, 5, os.path.join(HERE, 'data'))
