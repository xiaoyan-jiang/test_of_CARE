"""CARE AlphaComputation —— 检测层 + 严重度 alpha 修正版。

只改主逻辑（异常判定规则、trace 级聚合、alpha 严重度），
读/写文件的路径与格式保持与原脚本完全一致：
    输入  INPUT_DIR  : RawData_A/microservice/test/*.pkl
    特征  FEATURES_DIR: features/<filename>_features.txt （仅 history-σ 模式使用）
    输出  OUTPUT_DIR : NewLabeld_alpha_final/<filename>   （字段名不变）

原脚本的三处硬伤：
  1) history=None + cache="" -> `token in cache` 恒 False，3σ 的 mean/std 取故障窗口自身，
     故障把均值/方差抬高，故障样本反而落在正常区间；且没有任何代码向 cache 写过 reference 统计。
  2) threshold=1.0（1σ）+ 多特征取 max + “任一 span 异常即整条 trace 异常” -> 异常率爆到 55%。
  3) alpha 同样用窗口自身 mean/std，且 alpha<=1 截成 1 -> 根因边 alpha 常为 1，等于给根因减权。
"""
import itertools
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from trainticket_config import FEATURE_NAMES

DEBUG = True

# ---------------------------------------------------------------- 路径（与原脚本一致）
INPUT_DIR = r"G:\Transaction\Codes\CARE\Workstation\RawData_A\microservice\double_roots"
FEATURES_DIR = r"G:\Transaction\Codes\CARE\Workstation\features"
OUTPUT_DIR = r"G:\Transaction\Codes\CARE\Workstation\NewLabeld_alpha_final"
# 有 uninjected（无故障）数据时填它的目录，检测走论文的 3σ 口径；留 None 则走绝对 SLO
HISTORY_DIR = None

# ---------------------------------------------------------------- 检测参数
LAT_SLO = 1e6            # µs：单 span ≥1s 记异常
CPU_SLO = 80.0           # %：cpu_use ≥80 记异常
STATUS_ERRORS = (0.0, 503.0)   # 失败/不可用状态码（http_status 只能当类别，不能进 σ）
SIGMA = 3.0              # history-σ 模式的阈值
MIN_EDGES = 2            # history-σ 模式：trace 内不同异常边数 ≥2 才判异常
ABS_ANY_EDGE = True      # 绝对 SLO 模式：任一 span 越界即整条 trace 异常（与论文 max 语义一致）
MIN_HISTORY_ROWS = 20    # 某条边历史样本少于该值则不用其 mean/std

# ---------------------------------------------------------------- alpha（严重度）参数
LAT_OK = 1e5             # µs：正常量级 100ms，latency/LAT_OK = 超出正常多少倍
CPU_OK = 40.0            # %：正常量级，cpu_use/CPU_OK
STATUS_ALPHA = 10.0      # 状态错误是类别性异常，给一个固定严重度
LAT_CAP = 3e6            # µs：3s 以上一律按同一档处理。数据里有 5.2e10µs（≈14 小时）的坏行，
                         #     不截断会把某条 caller 边的 alpha 顶到 50 万，直接盖过根因
ALPHA_CAP = 100.0        # alpha 上限，防止极端值在加权频谱里“一票独大”

STATUS_COL = 'http_status'


# ---------------------------------------------------------------- 读文件（保持原逻辑）
def items_to_frame(items):
    """把每个 trace 的 item 摊平成 (source, target) 边一行。"""
    rows = []
    for item in items:
        trace_id = item.get('trace_id', '')
        label = item.get('label', None)
        s_t = item.get('s_t', [])
        for values, st_values in itertools.zip_longest(
                itertools.zip_longest(*(item.get(key, []) for key in FEATURE_NAMES), fillvalue=None),
                s_t, fillvalue=('', '')):
            if not isinstance(st_values, (tuple, list)) or len(st_values) != 2:
                continue
            if st_values[0] == '' or st_values[1] == '':
                continue
            row = {key: value for key, value in zip(FEATURE_NAMES, values)}
            row['trace_id'] = trace_id
            row['label'] = label
            row['source'], row['target'] = st_values
            rows.append(row)
    df = pd.DataFrame(rows)
    for c in FEATURE_NAMES:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def build_history_stats(history_dir):
    """{(source,target): (mean[], std[])}，由 uninjected 目录累加得到。"""
    files = sorted(f for f in os.listdir(history_dir) if f.endswith('.pkl'))
    acc = {}
    for fname in files:
        with open(os.path.join(history_dir, fname), 'rb') as f:
            items = pickle.load(f)
        df = items_to_frame(items)
        for (s, t), g in df.groupby(['source', 'target'], sort=False):
            arr = g[FEATURE_NAMES].to_numpy(dtype=float)
            n = arr.shape[0]
            s1, s2 = np.nansum(arr, axis=0), np.nansum(arr * arr, axis=0)
            if (s, t) in acc:
                a = acc[(s, t)]
                acc[(s, t)] = (a[0] + n, a[1] + s1, a[2] + s2)
            else:
                acc[(s, t)] = (n, s1, s2)
    stats = {}
    for k, (n, s1, s2) in acc.items():
        mean = s1 / n
        var = np.maximum(s2 / n - mean * mean, 0.0)
        stats[k] = (mean, np.sqrt(var), n)
    print(f'[history] {len(files)} 文件 / {len(stats)} 条边', flush=True)
    return stats


# ---------------------------------------------------------------- 主逻辑 1：异常判定
def edge_flags(df):
    """边级三路判定：延迟超 SLO、CPU 超 SLO、状态码错误。返回布尔数组。"""
    lat = df['latency'].to_numpy(dtype=float)
    cpu = df['cpu_use'].to_numpy(dtype=float)
    st = df[STATUS_COL].to_numpy(dtype=float)
    lat_bad = np.where(np.isnan(lat), False, lat >= LAT_SLO)
    cpu_bad = np.where(np.isnan(cpu), False, cpu >= CPU_SLO)
    st_bad = np.isin(st, list(STATUS_ERRORS))
    return lat_bad | cpu_bad | st_bad


def sigma_flags(df, stats):
    """history-σ：按边用正常期 mean/std 算 z（多特征取 max），返回 (z>σ, 是否可用)."""
    out = np.zeros(len(df), dtype=bool)
    used = False
    for key, g in df.groupby(['source', 'target'], sort=False):
        if stats is None or key not in stats or stats[key][2] < MIN_HISTORY_ROWS:
            continue
        used = True
        mu, sd, _ = stats[key]
        scale = np.maximum(sd, 1e-9)
        X = g[FEATURE_NAMES].to_numpy(dtype=float)
        z = np.abs(X - mu) / scale
        z = np.where(np.isnan(z), 0.0, z).max(axis=1)
        out[g.index.to_numpy()] = z > SIGMA
    return out, used


def detect(df, stats):
    """写 Ours-predict（边级 0/1）与 predict（trace 级 1.0/0.0）。"""
    edge = edge_flags(df)
    if stats is not None:
        sig, used = sigma_flags(df, stats)
        if used:
            edge = edge | sig
    df['Ours-predict'] = edge.astype(int)

    if stats is not None and not ABS_ANY_EDGE:
        # 论文口径的投票：同一条 trace 内不同异常边数 ≥ MIN_EDGES
        n_all = df.groupby('trace_id')[['source', 'target']].apply(lambda g: len(g.drop_duplicates()))
        n_flag = (df.loc[edge, ['trace_id', 'source', 'target']]
                  .drop_duplicates().groupby('trace_id').size())
        bad_tids = n_flag[n_flag >= np.minimum(MIN_EDGES, n_all.reindex(n_flag.index))].index
    else:
        bad_tids = df.loc[edge, 'trace_id'].unique()
    df['predict'] = df['trace_id'].isin(set(bad_tids)).astype(float)
    return df


# ---------------------------------------------------------------- 主逻辑 2：严重度 alpha
def assign_alpha(df):
    """alpha = 1 + 超出正常量级的部分（多特征取 max，避免特征个数带来的结构偏置）。

    原脚本用窗口自身 mean/std 算 z 再连乘，故障窗口内所有样本同样偏离 -> z≈0 -> alpha≈1，
    根因反而拿不到权重；这里改成绝对量级比，并用 max 而不是 prod。
    """
    lat = df['latency'].to_numpy(dtype=float)
    cpu = df['cpu_use'].to_numpy(dtype=float)
    st = df[STATUS_COL].to_numpy(dtype=float)
    lat = np.minimum(np.where(np.isnan(lat), 0.0, lat), LAT_CAP)
    lat_ratio = lat / LAT_OK
    cpu_ratio = np.where(np.isnan(cpu), 0.0, cpu / CPU_OK)
    st_factor = np.where(np.isin(st, list(STATUS_ERRORS)), STATUS_ALPHA, 1.0)
    alpha = np.maximum.reduce([np.ones(len(df)), lat_ratio, cpu_ratio, st_factor])
    df['alpha_product'] = np.minimum(alpha, ALPHA_CAP)
    return df


# ---------------------------------------------------------------- 批处理（原结构）
def process_file(input_file):
    print(f"Processing {input_file} started.")
    with open(input_file, 'rb') as file:
        data = pickle.load(file)
    filename = Path(input_file).name
    output_anomaly_file = os.path.join(OUTPUT_DIR, filename)

    df = items_to_frame(data)
    if df.empty:
        print(f"{filename}: 空表，跳过")
        return

    tic = time.time()
    df = detect(df, HISTORY_STATS)
    df = assign_alpha(df)
    toc = time.time()

    ab = df.groupby('trace_id')['predict'].first()
    print(f"  {filename:42s} traces={len(ab):5d} abnormal={int(ab.sum()):5d} "
          f"({ab.mean():5.1%}) time={toc - tic:.2f}s")

    with open(output_anomaly_file, 'wb+') as f:
        pickle.dump(df, f)


HISTORY_STATS = None

if __name__ == '__main__':
    if HISTORY_DIR:
        HISTORY_STATS = build_history_stats(HISTORY_DIR)

    files = [os.path.join(INPUT_DIR, f) for f in os.listdir(INPUT_DIR) if f.endswith('.pkl')]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(process_file, files))
    print(f"[done] {len(files)} 包 / {time.time() - t0:.1f}s")
