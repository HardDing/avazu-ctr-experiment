# FM / DeepFM 固定验证集数据规模实验

## 实验设计

一次读取 Avazu 前 1,200,000 行，通过 `random_state=42` 分层划分出固定 200,000 条验证集。其余 1,000,000 条训练池固定随机排序，分别取前 100k、500k、1M 构成嵌套训练集。每个规模下 FM 与 DeepFM 使用同一数据、仅由当前训练集建立的特征字典、相同 embedding_dim=16、Adam、学习率 0.001、batch size 2048、BCEWithLogitsLoss、最多 5 epoch 和 patience=2。最佳 checkpoint 由最低验证 LogLoss 决定。

## 实际结果

| Train size | Features | Model | Best epoch | AUC | LogLoss | Time (s) |
|---:|---:|---|---:|---:|---:|---:|
| 100,000 | 85,575 | FM | 5 | 0.761517 | 0.378869 | 10.95 |
| 100,000 | 85,575 | DeepFM | 2 | 0.756373 | 0.379236 | 11.18 |
| 500,000 | 270,522 | FM | 2 | 0.781580 | 0.365791 | 41.87 |
| 500,000 | 270,522 | DeepFM | 1 | 0.778196 | 0.367304 | 36.84 |
| 1,000,000 | 418,886 | FM | 2 | 0.795620 | 0.357865 | 107.97 |
| 1,000,000 | 418,886 | DeepFM | 1 | 0.794232 | 0.358204 | 91.17 |

## 分析

- 两个模型均持续受益于更多训练数据。100k 到 1M，FM AUC 增加 0.034103，DeepFM 增加 0.037859。
- DeepFM 与 FM 的 AUC 差距从 100k 的 0.005144 缩小到 1M 的 0.001389，LogLoss 差距也从 0.000367 缩小到 0.000338；但本次任何规模下 DeepFM 都未超过 FM。
- 训练规模增加后最佳 epoch 下降。DeepFM 在 500k/1M 均于第 1 轮达到最低验证 LogLoss，之后快速过拟合，说明当前深层部分的正则化或学习率仍需研究。
- 1M 时两模型非常接近，不能仅凭一次固定划分宣称结构性优劣；如用于正式模型选型，应补充多随机种子或时间外验证。

## 产物与复现

- `scale_comparison.csv`：每个规模和模型的最佳点
- `scale_epoch_metrics.csv`：逐轮真实指标
- `scale_auc_logloss.svg`：规模趋势图
- `training.log`：完整日志
- `config.json`：机器可读配置

```powershell
..\.venv\Scripts\python.exe scale_experiment.py --train-sizes 100000 500000 1000000 --val-size 200000 --epochs 5 --patience 2 --batch-size 2048 --output-dir results\scale_fixed_val_20261026
```

权重文件已生成但由 `.gitignore` 排除，避免提交大文件。
