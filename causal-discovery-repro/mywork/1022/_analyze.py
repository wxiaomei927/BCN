"""
_analyze.py —— 汇总统计 + 配对 Wilcoxon 检验 + 效应量 + 多重比较校正。

直接跑：
    D://develop//Anaconda//python.exe _analyze.py

只读 results/ 下的 csv，不改动任何结果文件。
"""
import csv, os, statistics as st
from scipy.stats import wilcoxon

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
METHODS = [('lges', 'LGES(Cons)'), ('lges_safe', 'LGES(Safe)'),
           ('causcale', 'CauScale'), ('sdcd', 'SDCD'), ('dicola', 'DiCoLa'),
           ('hybrid', 'HybridTopDown')]
DATASETS = ['d10', 'd20', 'd30']
METRICS = [('shd', 'SHD'), ('shd_skel', '骨架SHD'), ('dir_err', '方向错误'),
           ('prec', '精确率'), ('rec', '召回率'), ('f1', 'F1'),
           ('runtime_sec', '耗时(秒)')]


def load(m, d, k):
    """读一个 {方法}_{数据集}.csv。

    DiCoLa 输出 PAG 且不做定向，SHD 与方向错误对它不适用，
    CSV 里这两列留空，这里读成 None。
    """
    with open(os.path.join(BASE, f'{m}_{d}.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        v = (r[k] or '').strip()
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
    for d in DATASETS:
        print('=' * 104)
        print(f'数据集 {d}    各指标均值 ± 标准差（n=10）')
        print(f"{'方法':<12}" + ''.join(f'{n:>14}' for _, n in METRICS))
        for m, label in METHODS:
            cells = []
            for k, _ in METRICS:
                d0 = load(m, d, k)
                vals = [d0[s] for s in sorted(d0) if d0[s] is not None]
                if not vals:
                    cells.append(f'{"不适用":>13}')
                else:
                    sd = st.stdev(vals) if len(vals) > 1 else 0.0
                    cells.append(f'{st.mean(vals):>7.3f}±{sd:<5.3f}')
            print(f'{label:<12}' + ''.join(f'{c:>14}' for c in cells))
        print()


def tests():
    for d in DATASETS:
        print('=' * 104)
        print(f'数据集 {d}    配对 Wilcoxon 符号秩检验（n=10 配对种子）+ 效应量 + Holm 校正')
        for k, kname in [('shd', 'SHD'), ('f1', 'F1')]:
            # 只在该指标上有数据的方法之间做检验。
            # DiCoLa 的 SHD 为空（对 PAG 输出不适用），不参与 SHD 的检验。
            usable = []
            for m, label in METHODS:
                d0 = load(m, d, k)
                if all(v is not None for v in d0.values()):
                    usable.append((m, label))
            skipped = [label for m, label in METHODS if (m, label) not in usable]
            print(f'\n-- 指标 {kname} --')
            if skipped:
                print(f'   （不参与本指标检验：{"、".join(skipped)}）')
            names, ps, rows = [], [], []
            for i in range(len(usable)):
                for j in range(i + 1, len(usable)):
                    A, B = load(usable[i][0], d, k), load(usable[j][0], d, k)
                    a = [A[s] for s in sorted(A)]
                    b = [B[s] for s in sorted(B)]
                    try:
                        _, p = wilcoxon(a, b, zero_method='wilcox')
                    except ValueError:
                        p = 1.0
                    diffs = [x - y for x, y in zip(a, b)]
                    sd = st.stdev(diffs) if len(set(diffs)) > 1 else 0.0
                    cd = (st.mean(a) - st.mean(b)) / sd if sd > 0 else 0.0
                    names.append(f'{usable[i][1]} vs {usable[j][1]}')
                    ps.append(p)
                    rows.append((cd, cliffs_delta(a, b)))
            adj = holm(ps)
            print(f"{'对比':<30}{'原始p':>9}{'校正p':>9}{'Cohen d':>11}{'Cliff δ':>11}  结论")
            for i, nm in enumerate(names):
                cd, cl = rows[i]
                tag = '显著' if adj[i] < 0.05 else '不显著'
                print(f'{nm:<30}{ps[i]:>9.4f}{adj[i]:>9.4f}{cd:>11.3f}{cl:>11.3f}  {tag}')
        print()


if __name__ == '__main__':
    summary()
    tests()
