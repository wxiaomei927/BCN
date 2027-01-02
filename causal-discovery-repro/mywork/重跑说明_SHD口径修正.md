# SHD 口径修正后的重跑说明

## 为什么重跑

`evaluate.py` 原先的 `dir_err` 把「漏掉的有向真值边」也计进了方向错误，
于是 SHD = 骨架错边数 + 方向错边数里，漏边被记了两次。
修正后方向错只在「骨架上双方都有的边」里统计，与 LGES 官方 `cpdag_shd` 一致
（已用 400 组随机图、600 组含无向真值边、500 组估计含无向边、真实数据加 200 组扰动逐例对照，全部相等）。

两个合成实验的真值是纯 DAG，修正值唯一且可由已有汇总数字精确反推，**不用重跑**。
Light Tunnel 与 CauScale 的真值是 MEC（含不可定向的无向边），
修正值需要知道估计图对那些边的具体处理，汇总数字里没有这个信息，**必须重跑**。

## 重跑前已做的准备

1. `evaluate.py` 已换成修正版（工作目录 4 处、交付包 4 处，共 8 处）。
2. 两个 worker 已改：每次运行除结果 json 外，另存一份估计图 `*_est.npy`。
   以后再调评测口径，直接拿这些 npy 重算即可，不必重跑方法。
3. 旧的 results 已备份到 `mywork/_backup_results_20261115/`。
4. 种子设置未动，方法输出应与原表逐位一致（实测 LGES 已验证：
   prec/rec/f1/边数/骨架错全部相同，只有 SHD 与方向错变）。

## 需要跑什么

### Light Tunnel（约 1.8 小时）

```bash
cd /d/code/causal-discovery-repro/mywork/lt
D:/code/envs/lges/Scripts/python.exe    run_lt.py lges
D:/code/envs/lges/Scripts/python.exe    run_lt.py lges_safe
D:/code/envs/hybrid/Scripts/python.exe  run_lt.py hybrid
D:/code/envs/causcale/Scripts/python.exe   run_lt.py causcale
D:/code/envs/sdcd/Scripts/python.exe    run_lt.py sdcd
```

DiCoLa 输出 PAG、只有骨架类指标，不受影响，**不用跑**。
前三条加起来约 3 分钟，后两条是主力（CauScale 约 48 分钟、SDCD 约 58 分钟）。

### CauScale（约 1.1 小时）

```bash
cd /d/code/causal-discovery-repro/mywork/causcale
D:/code/envs/sdcd/Scripts/python.exe    run_causcale.py sdcd
D:/code/envs/hybrid/Scripts/python.exe  run_causcale.py hybrid
```

只有这两个方法有结果。LGES 两个变体与 CauScale 上次已确认超时、无结果，不用跑；
DiCoLa 是 PAG，不用跑。

注意：`run_causcale.py` 默认跳过已存在的 json，重跑前需先删旧文件：

```bash
cd /d/code/causal-discovery-repro/mywork/causcale
rm -f results/sdcd_g*.json results/hybrid_g*.json
```

## 跑完后

```bash
cd /d/code/causal-discovery-repro/mywork/causcale
D:/code/envs/sdcd/Scripts/python.exe summarize_causcale.py
```

（summary 脚本读的字段名没变，新 json 会直接带上修正后的 SHD 与方向错。）

跑完告我一声，剩下的表格与文档更新我来做。
