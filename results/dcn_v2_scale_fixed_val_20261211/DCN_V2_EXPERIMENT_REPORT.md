# DCN-V2 固定验证集规模实验报告

## 实验目的

在现有 FM、Wide & Deep、DeepFM 的统一流程中加入并行结构 DCN-V2，验证显式高阶交叉网络能否随训练数据增加缩小与 FM 的性能差距。

## 公平性设置

- 数据：Avazu，固定 1,000,000 条训练池和同一份 200,000 条分层验证集。
- 训练子集：训练池的嵌套前缀 100k、500k、1M。
- 模型：FM、Wide & Deep、DeepFM、DCN-V2 共享数据划分、全局特征映射、随机种子和评价口径。
- DCN-V2：Embedding 维度 16，3 层全秩 Cross Network，与 128/64 MLP 并行，Dropout 0.2。
- 优化：Adam，学习率 0.001，Batch Size 2048，最多 5 Epoch，Patience 2，以最低验证 LogLoss 选择 Checkpoint。
- 环境：CPU，随机种子 42；四模型全流程耗时 562.24 秒。

## 真实实验结果

| 训练规模 | FM AUC / LogLoss | Wide & Deep AUC / LogLoss | DeepFM AUC / LogLoss | DCN-V2 AUC / LogLoss |
|---:|---:|---:|---:|---:|
| 100k | **0.761517 / 0.378869** | 0.754953 / 0.380401 | 0.756373 / 0.379236 | 0.754539 / 0.379850 |
| 500k | **0.781580 / 0.365791** | 0.777515 / 0.367809 | 0.778196 / 0.367304 | 0.777520 / 0.367819 |
| 1M | **0.795620 / 0.357865** | 0.793840 / 0.358512 | 0.794232 / 0.358204 | 0.792780 / 0.359162 |

## 结果分析

DCN-V2 的 AUC 随训练规模由 0.754539 提升至 0.792780，与 FM 的差距由 0.006978 缩小至 0.002840，说明更多数据能改善显式交叉参数的估计。但 DCN-V2 在三个规模下均未超过 FM 或 DeepFM，1M 时也落后 Wide & Deep 0.001059。

DCN-V2 在 100k 的最佳点为第 2 轮，在 500k 和 1M 均为第 1 轮。1M 时验证 LogLoss 从第 1 轮的 0.359162 恶化到第 3 轮的 0.419775，而训练 Loss 持续下降，表明当前全秩交叉网络在该配置下快速过拟合。该结论只适用于当前随机种子、最大 1M 样本和未调优的 DCN-V2 baseline；尚不能代表低秩或 Mixture-of-Experts 版本的效果。

## 复现命令

```powershell
..\.venv\Scripts\python.exe scale_experiment.py `
  --train-sizes 100000 500000 1000000 `
  --pool-size 1000000 `
  --val-size 200000 `
  --epochs 5 `
  --patience 2 `
  --batch-size 2048 `
  --num-cross-layers 3 `
  --output-dir results\dcn_v2_scale_fixed_val_20261211
```

## 产物

- `scale_comparison.csv`：各模型最佳结果。
- `scale_epoch_metrics.csv`：逐轮训练和验证指标。
- `scale_auc_logloss.svg`：AUC 与 LogLoss 趋势图。
- `training.log`：完整训练日志。
- `config.json`：实验参数与运行环境。
- `train_*/best_*.pt`：各规模、各模型最佳 Checkpoint（由 Git 忽略）。
