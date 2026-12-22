# Avazu FM vs DeepFM 可复现实验报告

## 结论

在完全相同的 100,000 条训练样本、20,000 条验证样本、类别编码、embedding 维度、优化器、学习率和评估口径下，本次 FM 优于 DeepFM。FM 最佳验证 AUC 为 0.777793、LogLoss 为 0.389022；DeepFM 分别为 0.754594、0.402941。

DeepFM 的训练损失持续下降，但验证 LogLoss 从第 1 轮开始恶化，验证 AUC 在第 3 轮明显下降，属于小数据条件下的过拟合，不应解读为 DeepFM 架构普遍弱于 FM。

## 环境与数据

- Windows 10，Python 3.12.0
- PyTorch 2.14.0+cpu，仅 CPU
- pandas 3.0.3，scikit-learn 1.9.0
- 数据：`train/train.csv` 的前 120,000 行，仅使用现有 22 个类别字段和 `click`
- 固定随机种子：42
- 分层随机划分：100,000 train / 20,000 validation
- 特征字典仅由训练集构建，验证集未见类别映射到 `_UNK_`
- 训练与验证 CTR：0.17477 / 0.17475
- 全局类别特征数：53,657

完整机器可读配置见 `config.json`。

## 公平性设置

两个模型共享同一份数据划分、特征映射、DataLoader、embedding_dim=16、batch_size=1024、Adam(lr=0.001)、BCEWithLogitsLoss，以及 AUC/LogLoss 实现。最多训练 5 epoch，以验证 LogLoss 为 checkpoint 与 early stopping 标准，patience=2，min_delta=1e-4。DeepFM 隐层为 128/64，dropout=0.2。

## 实际结果

| Model | Best epoch | Validation AUC | Validation LogLoss | Train loss | Time (s) |
|---|---:|---:|---:|---:|---:|
| FM | 4 | 0.777793 | 0.389022 | 0.335501 | 6.28 |
| DeepFM | 1 | 0.754594 | 0.402941 | 0.450251 | 4.82 |

逐轮指标在 `epoch_metrics.csv`，最佳点汇总在 `comparison.csv`，图表在 `auc_logloss_comparison.svg`，完整控制台日志在 `training.log`。

## 复现命令

从本目录的上一级项目代码目录执行：

```powershell
..\.venv\Scripts\python.exe -m unittest test_ctr_smoke.py -v
..\.venv\Scripts\python.exe ctr_experiment.py --train-size 100000 --val-size 20000 --epochs 5 --patience 2 --output-dir results\fm_deepfm_100k_20261026
```

输出目录非空时脚本默认拒绝覆盖；确需重跑到同一路径时必须显式传入 `--overwrite`。建议复现实验时使用新的输出目录以保留本次结果。

## 局限性

1. 本次只使用 Avazu 全量数据中的前 120,000 行，无法代表 4,000 万级全量训练下的结论。
2. CPU 和交付时间约束下只验证了一组 DeepFM 容量与正则化配置，没有进行超参数搜索。
3. 当前仍是随机分层验证，而不是更贴近线上场景的按时间切分；为保持与现有 FM 项目口径一致，本次没有擅自改动评价标准。
4. 模型 checkpoint 被 `.gitignore` 排除，避免误提交权重；CSV、SVG、日志和报告可提交审计。
