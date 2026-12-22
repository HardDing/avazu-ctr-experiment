# Wide and Deep 人工交叉特征消融实验

## 实验目的

验证Wide分支加入预先指定的人工交叉后，能否改善当前Wide and Deep基线。为避免交叉特征同时增强Deep分支造成归因混乱，原始22个字段进入Wide和Deep两路，新增交叉只进入Wide线性分支。

实验严格复用固定验证集规模实验中的同一100k训练子集和200k验证集。交叉组合及0/1/3/5分组在查看结果前固定，Feature Map只由训练集构建，验证集未知组合映射到`_UNK_`。所有组使用相同Seed、Embedding、DNN、优化器、批次顺序和最低验证LogLoss选模标准。

## 预注册交叉顺序

1. `site_id x device_type`
2. `app_id x device_type`
3. `banner_pos x site_category`
4. `app_category x device_conn_type`
5. `C14 x device_type`

`cross_1`使用前1组，`cross_3`使用前3组，`cross_5`使用全部5组。

## 实际结果

| 分组 | 交叉数 | Wide特征数 | 参数量 | 最佳Epoch | AUC | LogLoss |
|---|---:|---:|---:|---:|---:|---:|
| cross_0 | 0 | 85,575 | 1,508,281 | 2 | 0.754953 | 0.380401 |
| cross_1 | 1 | 86,703 | 1,509,409 | 2 | 0.753033 | 0.381523 |
| cross_3 | 3 | 87,925 | 1,510,631 | 2 | 0.754445 | 0.380227 |
| cross_5 | 5 | 88,611 | 1,511,317 | 2 | **0.755726** | **0.379578** |

## 分析

`cross_5`是唯一同时改善两个指标的配置。相对无交叉基线，AUC提升0.000773，LogLoss下降0.000823，参数量增加3,036，约增加0.20%。收益存在但幅度较小，不能表述为显著提升。

单独加入`site_id x device_type`后，AUC下降0.001919、LogLoss恶化0.001122；加入前3组后LogLoss改善0.000174，但AUC仍下降0.000508。这说明人工交叉的效果依赖组合关系，并非交叉数量越多越好，也说明预先登记组合和保留负结果是必要的。

四组均在第2轮达到最低验证LogLoss，第3轮后明显过拟合。增加交叉没有解决深度分支过拟合问题，因此后续不应通过继续堆叠大量高基数交叉追求指标。

## 结论与下一步

当前实验支持在Wide分支保留这5组交叉作为候选配置，但提升不足以直接认定为稳定收益。若用于最终模型结论，应至少补充3个随机种子并报告均值和标准差。模型演进的下一步可以实现DCN-V2，用可学习Cross Network替代继续手工枚举交叉，并与无交叉WideDeep、5交叉WideDeep、DeepFM和FM使用同一验证口径比较。

## 产物

- `cross_ablation_results.csv`：四组最佳点
- `cross_ablation_epoch_metrics.csv`：逐轮指标
- `cross_ablation_comparison.svg`：指标对比图
- `training.log`：完整日志
- `config.json`：数据、模型和预注册交叉配置
- `cross_*/best_cross_*.pt`：本地Checkpoint，由Git忽略
