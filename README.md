# CARE 微服务根因定位复现

CARE（ICSE'22）在 Train-Ticket 数据集上的复现代码与结果。流程分三步：选特征 → 异常检测 + alpha 计算 → 加权频谱排序。

## 目录

| 文件 | 作用 |
|---|---|
| `run_selecting_features.py` | Fisher 判别比选特征，输出 `features/<包名>_features.txt` |
| `AnomalyDetection_alphacomputation_fixed.py` | 异常检测 + alpha（严重度）计算，输出 `NewLabeld_alpha_final/<包名>.pkl` |
| `weightedSpectrumAnalysis.py` | 单根因的加权频谱排序（M2/Ochiai/Dstar2/RussellRao），输出 xlsx |
| `weightedSpectrumAnalysis-doubleRoots.py` | 双根因版本，同时给出两个根因的名次 |
| `_orig_b_b.py` | 附加：M2 打分加 β 严重度加权的排序器（`CARE_BETA` 环境变量控制） |
| `results/ms/` | 单根因 176 包的排序结果（四种相似度） |
| `results/double_roots/` | 11 个双根因包的排序结果（四种相似度） |
| `RawData_A/readme.md` | 原始数据集说明（数据本体见下文） |

## 运行

```powershell
# 1) 选特征
python run_selecting_features.py

# 2) 检测 + alpha
python AnomalyDetection_alphacomputation_fixed.py

# 3) 排序（单根因）
python weightedSpectrumAnalysis.py

# 3') 排序（双根因）
python weightedSpectrumAnalysis-doubleRoots.py
```

脚本里的 `INPUT_DIR` / `OUTPUT_DIR` / `FEATURES_DIR` 是绝对路径，换机器跑之前先改这三处。

依赖：`pandas`、`numpy`、`networkx`、`openpyxl`。排序脚本文件头还 import 了 `matplotlib`、`infomap`、`community`、`plotly`、`adjustText`，但这些只用于画图，实际打分不依赖；本机没装时可用空实现垫片（见 `.gitignore` 里排除的 `_stubs/` 做法）。

## 关于数据

`RawData_A` 共 215 个 `.pkl`（约 790 MB），其中两个文件超过 GitHub 单文件 100 MB 限制，因此未纳入版本库。数据获取方式见 `RawData_A/readme.md`；下载后放到本地 `RawData_A/` 下即可直接运行（脚本用的是绝对路径，注意同步修改）。
