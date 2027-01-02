"""
_analyze_mech.py —— 「线性机制比例」扫描实验的汇总统计与配对检验。

直接跑（需要 scipy，用 Anaconda 的解释器）：
    D:\\develop\\Anaconda\\python.exe _analyze_mech.py

只读 results/ 下的 csv，不改动任何结果文件。

统计口径与 mywork/1022/_analyze.py 一致：
  - 各配置报均值 ± 标准差
  - 三个配置共享同一批种子（配对设计），故用配对 Wilcoxon 符号秩检验
  - 多重比较用 Holm-Bonferroni 校正
"""

import csv
import os
import statistics as st
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'results')

METHODS = [('lges', 'LGES(Cons)'), ('lges_safe', 'LGES(Safe)'),
           ('causcale', 'CauScale'), ('sdcd', 'SDCD'), ('dicola', 'DiCoLa'),
           ('hybrid', 'HybridTopDown')]
CONFIGS = ['nl0', 'mix50', 'lin100']
CONFIG_NAMES = {
    'nl0': '全部非线性 (0%)',
    'mix50': '混合机制 (50%)',
    'lin100': '全部线性 (100%)',
}
METRICS = [('shd', 'SHD'), ('shd_skel', '骨架SHD'), ('dir_err', '方向错误'),
           ('prec', '精确率'), ('rec', '召回率'), ('f1', 'F1'),
           ('n_edges_est', '预测边数'),
           ('runtime_sec', '耗时(秒)')]


def load(method, config, key):
    """读一个 {方法}_{配置}.csv。

    DiCoLa 输出 PAG 且不做定向，SHD 与方向错误对它不适用，
    CSV 里这两列留空，这里读成 None。
    """
    path = os.path.join(BASE, f'{method}_{config}.csv')
    if not os.path.exists(path):
        raise SystemExit(
            f'缺少结果文件：{path}\n'
            f'请先运行该方法，例如：\n'
            f'  D:\\code\\envs\\causcale\\Scripts\\python.exe '
            f'D:\\code\\causal-discovery-repro\\mywork\\mech\\run_mech.py {method}')
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        v = (r[key] or '').strip()
        out[int(r['seed'])] = float(v) if v != '' else None
    return out


def cliffs_delta(a, b):
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))


def holm(ps):
    """Holm-Bonferroni 校正，返回校正后的 p 值列表。"""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * ps[i])
        running = max(running, adj)
        out[i] = running
    return out


def summary():
    for config in CONFIGS:
        print('=' * 104)
        print(f'配置 {config}    {CONFIG_NAMES[config]}'
              f'    各指标均值 ± 标准差')
        print(f"{'方法':<12}" + ''.join(f'{n:>14}' for _, n in METRICS))
        for m, label in METHODS:
            cells = []
            for k, _ in METRICS:
                d = load(m, config, k)
                vals = [d[s] for s in sorted(d) if d[s] is not None]
                if not vals:
                    cells.append(f'{"不适用":>13}')
                else:
                    sd = st.stdev(vals) if len(vals) > 1 else 0.0
                    cells.append(f'{st.mean(vals):>7.3f}±{sd:<5.3f}')
            print(f'{label:<12}' + ''.join(f'{c:>14}' for c in cells))
        print()

    # 同一方法跨配置的对比
    print('=' * 104)
    print('各方法跨配置的 SHD、F1 与预测边数（观察随线性机制比例的变化趋势）')
    print(f"{'方法':<12}{'配置':<22}{'SHD':>16}{'F1':>16}{'预测边数':>14}")
    for m, label in METHODS:
        for config in CONFIGS:
            d_shd = load(m, config, 'shd')
            d_f1 = load(m, config, 'f1')
            d_e = load(m, config, 'n_edges_est')
            sv = [d_shd[s] for s in sorted(d_shd) if d_shd[s] is not None]
            fv = [d_f1[s] for s in sorted(d_f1)]
            ev = [d_e[s] for s in sorted(d_e)]
            if sv:
                sd_s = st.stdev(sv) if len(sv) > 1 else 0.0
                shd_txt = f'{st.mean(sv):>8.2f}±{sd_s:<6.2f}'
            else:
                shd_txt = f'{"不适用":>15}'
            print(f'{label:<12}{CONFIG_NAMES[config]:<22}'
                  f'{shd_txt}'
                  f'{st.mean(fv):>8.3f}±{st.stdev(fv):<6.3f}'
                  f'{st.mean(ev):>8.2f}±{st.stdev(ev):<6.2f}')
        print()


def tests():
    """跨配置的配对 Wilcoxon 检验。

    三个配置共享同一批种子（配对设计），因此可以检验
    「同一方法在不同线性机制比例下的表现是否存在显著差异」。
    """
    for m, label in METHODS:
        print('=' * 104)
        print(f'{label}    跨配置的配对 Wilcoxon 符号秩检验（n=10 配对种子）'
              f' + 效应量 + Holm 校正')
        for k, kname in [('shd', 'SHD'), ('f1', 'F1')]:
            # DiCoLa 的 SHD 为空（对 PAG 输出不适用），跳过该指标的检验
            if all(load(m, c, k)[s] is None for c in CONFIGS
                   for s in load(m, c, k)):
                print(f'\n-- 指标 {kname} --  不适用（PAG 输出，SHD 无定义），跳过')
                continue
            print(f'\n-- 指标 {kname} --')
            names, ps, rows = [], [], []
            for i in range(len(CONFIGS)):
                for j in range(i + 1, len(CONFIGS)):
                    A, B = load(m, CONFIGS[i], k), load(m, CONFIGS[j], k)
                    a = [A[s] for s in sorted(A)]
                    b = [B[s] for s in sorted(B)]
                    try:
                        _, p = wilcoxon(a, b, zero_method='wilcox')
                    except ValueError:
                        p = 1.0
                    diffs = [x - y for x, y in zip(a, b)]
                    sd = st.stdev(diffs) if len(set(diffs)) > 1 else 0.0
                    cd = (st.mean(a) - st.mean(b)) / sd if sd > 0 else 0.0
                    names.append(f'{CONFIG_NAMES[CONFIGS[i]]} vs '
                                 f'{CONFIG_NAMES[CONFIGS[j]]}')
                    ps.append(p)
                    rows.append((cd, cliffs_delta(a, b)))
            adj = holm(ps)
            print(f"{'对比':<44}{'原始p':>9}{'校正p':>9}"
                  f"{'Cohen d':>11}{'Cliff δ':>11}  结论")
            for i, nm in enumerate(names):
                cd, cl = rows[i]
                tag = '显著' if adj[i] < 0.05 else '不显著'
                print(f'{nm:<44}{ps[i]:>9.4f}{adj[i]:>9.4f}'
                      f'{cd:>11.3f}{cl:>11.3f}  {tag}')
        print()


def main():
    summary()
    tests()


if __name__ == '__main__':
    main()
