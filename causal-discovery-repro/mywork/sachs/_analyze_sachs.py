"""
_analyze_sachs.py —— 汇总真实数据实验结果，生成 csv 与 Excel

只读 results/*.json，不调用任何方法。

重复次数的设定：
  · LGES（两个变体）与 Hybrid Top-Down 确定性，只跑一次，标准差记 0。
  · CauScale、SDCD、DiCoLa 各跑 10 次，报均值 ± 标准差。
    依据是实测随机局部搜索方法 含无种子随机调用，同一份数据连续 5 次
    得到 5 个不同拓扑序，召回率在 0.53~0.71 之间波动；
    SDCD 的网络初始化含随机性；DiCoLa 虽无显式随机调用，但用 set()
    存变量集合，其迭代顺序依赖 Python 哈希种子，跨进程结果不同，
    故每个种子配一个不同的 PYTHONHASHSEED 后同样按 10 次统计；
    学界在 Sachs 上报均值±标准差是通行做法（如SSTS 5 seeds、
    SVI-DAG、CaPS、Arrow 100 subsamples 等均为均值±标准差）。
    报均值而非中位数，是为与合成实验（mywork/1022）口径一致。

用法：
    D:\\develop\\Anaconda\\python.exe _analyze_sachs.py

注意：lges / causcale / sdcd 三个虚拟环境都没装 openpyxl，
必须用Anaconda 或其他装了 openpyxl 的解释器跑，否则只会生成 csv。
"""

import os
import csv
import json

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')

METHOD_ORDER = ['lges', 'lges_safe', 'causcale', 'sdcd', 'dicola', 'hybrid']
METHOD_LABEL = {
    'lges': 'LGES (ConservativeInsert)',
    'lges_safe': 'LGES (SafeInsert)',
    'causcale': 'CauScale',
    'sdcd': 'SDCD',
    'dicola': 'DiCoLa',
    'hybrid': 'Hybrid Top-Down (NeurIPS 2024)',
}

COLUMNS = [
    ('shd', 'SHD'),
    ('shd_skel', '骨架SHD'),
    ('dir_err', '方向错'),
    ('prec', '精确率'),
    ('rec', '召回率'),
    ('f1', 'F1'),
    ('n_edges_est', '预测边数'),
    ('runtime', '运行时间(s)'),
]

NOTE = ('数据：bnlearn Sachs 853行x11列纯观测连续；真值：17边共识网络 DAG 的 MEC'
        '（该网络无 v-结构，MEC 中 17 条边全无向，故方向错恒为 0，'
        '评测区分度在骨架项）；CauScale、SDCD 与 DiCoLa 各运行 10 次取均值±标准差（DiCoLa 每次配不同的 PYTHONHASHSEED），'
        'LGES 与 Hybrid Top-Down 确定性故只运行一次。'
        'DiCoLa 输出 PAG（端点含圆头）且官方实现只输出骨架、不做定向，'
        '故 SHD 与方向错对它不适用，表中记为「—」。')


def collect():
    rows = []
    for m in METHOD_ORDER:
        p = os.path.join(RESULTS, f'sachs_{m}.json')
        if not os.path.exists(p):
            raise FileNotFoundError(
                f'缺少结果文件：{p}\n请先跑完：python run_sachs.py')
        with open(p, encoding='utf-8') as f:
            res = json.load(f)
        row = {'method': m, 'label': METHOD_LABEL[m], 'n_runs': res.get('n_runs', 1)}
        for k, _ in COLUMNS:
            # DiCoLa 的结果里没有 shd / dir_err（对 PAG 输出不适用），读成 None
            row[k] = res.get(k)
            row[k + '_std'] = res.get(k + '_std', 0.0)
        rows.append(row)
    return rows


def fmt(row, k):
    """确定性方法不显示 ±0.00，避免看起来像也做了多次。"""
    v, sd = row[k], row[k + '_std']
    if v is None:
        return '—'
    if row['n_runs'] == 1:
        if k == 'runtime':
            return f'{v:.3f}'
        return f'{v:g}' if isinstance(v, (int, float)) else str(v)
    if k == 'runtime':
        return f'{v:.3f}±{sd:.3f}'
    return f'{v:.4f}±{sd:.4f}'


def write_csv(rows):
    path = os.path.join(RESULTS, 'sachs_summary.csv')
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['方法', '运行次数'] + [label for _, label in COLUMNS])
        for r in rows:
            w.writerow([r['label'], r['n_runs']] + [fmt(r, k) for k, _ in COLUMNS])
    return path


def write_xlsx(rows):
    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    except ImportError:
        print('未安装 openpyxl，跳过 Excel 生成。'
              '请改用 D:\\develop\\Anaconda\\python.exe 运行本脚本。')
        return None

    path = os.path.join(RESULTS, 'sachs_summary.xlsx')
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Sachs真实数据'

    ws['A1'] = NOTE
    ws['A1'].alignment = Alignment(wrap_text=True, vertical='top')
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=10)
    ws.row_dimensions[1].height = 60
    ws['A1'].font = Font(size=9, italic=True, color='666666')

    ws.append([])
    head = ['方法', '运行次数'] + [label for _, label in COLUMNS]
    ws.append(head)

    head_fill = PatternFill('solid', fgColor='D9E2F3')
    thin = Side(style='thin', color='BFBFBF')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for c in ws[3]:
        c.font = Font(bold=True)
        c.fill = head_fill
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = border

    for r in rows:
        ws.append([r['label'], r['n_runs']] + [fmt(r, k) for k, _ in COLUMNS])
        for c in ws[ws.max_row]:
            c.border = border
            if c.column > 1:
                c.alignment = Alignment(horizontal='center')

    ws.column_dimensions['A'].width = 28
    ws.column_dimensions['B'].width = 9
    for i in range(3, 11):
        ws.column_dimensions[chr(64 + i)].width = 15

    wb.save(path)
    return path


def main():
    rows = collect()
    print('=' * 96)
    print('真实数据实验结果（Sachs 853x11，17边共识网络 MEC 口径）')
    print('=' * 96)
    head = ['方法', '次数', 'SHD', '骨架SHD', '方向错', '精确率', '召回率', 'F1', '预测边数', '时间(s)']
    widths = [26, 5, 15, 15, 6, 15, 15, 15, 13, 13]
    print(''.join(str(h).ljust(w) for h, w in zip(head, widths)))
    for r in rows:
        vals = [r['label'], r['n_runs']] + [fmt(r, k) for k, _ in COLUMNS]
        print(''.join(str(v).ljust(w) for v, w in zip(vals, widths)))
    print()
    print('说明：')
    print('  1. 方向错恒为 0，因该网络无 v-结构，纯观测数据下方向不可识别。')
    print('  2. CauScale、SDCD 与 DiCoLa 含随机成分，各跑 10 次报均值±标准差；'
          'LGES 与 Hybrid Top-Down 确定性，只跑一次。')
    print('  3. 空图的 SHD 等于真值边数 17，故 SHD=17 意味着与"什么都不输出"等价，')
    print('     需结合预测边数与精确率一起看。')
    print('  4. DiCoLa 输出 PAG 且官方实现只输出骨架、不做定向，'
          'SHD 与方向错对它没有定义，表中记为「—」；'
          '它与其它方法可比的是骨架SHD、精确率、召回率、F1 与运行时间。')

    print()
    print('已写出：', write_csv(rows))
    p = write_xlsx(rows)
    if p:
        print('已写出：', p)


if __name__ == '__main__':
    main()