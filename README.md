# Avazu CTR Prediction：FM、DeepFM、Wide & Deep 与 DCN-V2

本项目基于 Avazu 广告点击数据，构建统一、可复现的 CTR 模型训练与对比框架，覆盖 FM、DeepFM、Wide & Deep 和 DCN-V2，并使用统一数据划分、Early Stopping、Checkpoint、AUC 与 LogLoss 评价流程。

## 项目结构

```text
.
├─ src/avazu_ctr/
│  ├─ data.py               # 数据读取、编码与固定划分
│  ├─ training.py           # 训练、评估和Early Stopping
│  └─ models/               # FM、DeepFM、Wide & Deep、DCN-V2
├─ scripts/
│  ├─ run_benchmark.py      # 统一模型基准实验
│  ├─ run_scale_experiment.py
│  ├─ tune_deepfm.py
│  └─ tune_wide_crosses.py
├─ tests/                   # 端到端Smoke Test
├─ results/                 # CSV、图表、配置和实验报告
├─ legacy/                  # 早期LR、LightGBM和旧FM代码
└─ pyproject.toml

快速开始
1.安装项目
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
2.准备数据
将解压后的Avazu数据放在
train/train.csv
原始数据不会提交到git仓库
3.运行测试
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
4.运行统一基准实验
.\.venv\Scripts\python.exe scripts/run_benchmark.py --train-size 100000 --val-size 20000 --output-dir results/benchmark_100k
5.运行固定验证集规模实验
.\.venv\Scripts\python.exe scripts/run_scale_experiment.py --train-sizes 100000 500000 1000000 --pool-size 1000000 --val-size 200000 --output-dir results/scale_fixed_val















## 1.项目背景
本项目基于 Avazu 广告点击率预测数据集，构建 CTR 预估 baseline，用于理解广告排序中的点击率建模过程

## 2.数据集说明
- 数据来源：Avazu CTR Prediction
- 样本规模：根据实验配置使用 100k、500k 或 1M 训练样本；固定验证集规模实验使用 200k 验证样本
- 标签字段：click
- 评估指标：AUC、LogLoss

## 3.数据探索
- 样本数量：100000
- 特征数量：df.shape[1] - 2/len(cat_cols)
- click = 0 占比：0.8251
- click = 1 占比：0.1749
- 是否存在缺失值：无

## 4. 方法流程
~~~ text
读取数据 → 数据探索 → 特征编码 → 划分训练集/测试集 → 训练LR baseline → 评估AUC/LogLoss
~~~

## 5.模型方法
### 5.1 Logistic Regression Baseline
本项目首先使用Logistic Regression 作为 CTR 预估的 Baseline 模型。CTR 预测可以被建模为二分类问题，模型输入为一条广告曝光记录的特征，输出为该广告被点击的概率
Logistic Regression 的作用不是追求最优效果，而是验证以下流程是否正确：
 ·数据读取
 ·缺失值处理
 ·类别特征编码
 ·训练集与测试集划分
 ·模型训练
 ·AUC与LogLoss划分
 由于Avazu数据集中大量字段为类别特征，本项目初始版本使用Label Encoding将类别字段转换为数值。该方法实现简单，适合快速跑通baseline。

### 5.2 LightGBM Baseline
在完成Logistic Regression Baseline后，本项目进一步引入LightGBM作为树模型baseline。相比Logistic Regression，LightGBM 能够建模非线性特征关系，并通过多棵决策树的集成提升预测效果。
本实验仍使用22个类别特征作为输入，并采用Label Encoding 将类别字段转换成为整数编码。LightGBM对非线性特征组合的建模能力较强，因此可以作为后续深度CTR模型之前的重要对比基线。


### 5.3FM DEMO
首先从零实现FM核心公式并通过toy example验证二阶交互计算，再扩展到Avazu高稀疏特征上的实际CTR训练
## 6.实验结果
|Model|Features|Encoding|Auc|LogLoss|

|Logistic Regression|22 categorical features|Label Encoding|0.619|0.450|
|Logistic Regression|22 categorical features|One-Hot  Encoding|0.769|0.395|
|Logistic Regression|22 categorical features|One-Hot  Encoding + time feature |0.769|0.395|
|LightGBM|22 categorical features|Label Encoding|0.742|0.407|

|FM| EMBEDDING|0.7729|0.3958|
|FM dataset scale|
|Data Size: 100,000 | Features:  46504 | Best Epoch: 4 | AUC:0.7722 | LogLoss:0.3935
|Data Size: 500,000 | Features: 194400 | Best Epoch: 2 | AUC:0.7873 | LogLoss:0.3704
|Data Size: 1,000,000 | Features: 357252|Best Epoch: 2 | AUC:0.7869 | LogLoss:0.3692

|FM Fixed-Validation Training-Size Sensitivity Results|
Train Size:100,000 | Val Size: 200,000 | Features:  85575 | Best Epoch: 3 | AUC:0.7598
Train Size:500,000 |Val Size: 200,000 | Features: 270522 | Best Epoch: 2 | AUC:0.7803
Train Size:1,000,000|Val Size: 200,000 | Features: 418886 | Best Epoch: 1 | AUC:0.7914




FM消融实验
Embedding Dim|Best Epoch|Best Auc|Best LogLoss|现象|
8|5|0.7707|0.3942|仍在继续学习|
16|5|0.7717|0.3942|仍在继续学习|
32|4|0.7722|0.3935|效果最好，但第五轮开始过拟合

### 6.1Label Encoding 与One-Hot Encoding 的影响
·与LabelEncoding相比，one-hot encoding不会为无序类别特征引入人为大小关系，更适合logistic regression ，但one-hot会显著增加特征维度，训练速度和内存开销更高
·与Label Encoding相比，one-hot encoding的AUC从0.619提升到了0.769，logloss从0.450降到了0.395，说明one-hot encoding更加适合处理无序类别特征
·lebel encoding会为类别特征引入人为大小关系，例如不同的site_id会被编码成不同整数，logistic regression 会错误地学习这些数值大小关系，而one-hot encoding 会将每个类别表示为独立维度，更加适合CTR场景中高维稀疏特征的特点
### 6.2 LightGBM 分析
LightGBM 使用Label Encoding 后取得AUC = 0.742 LogLoss = 0.407
虽然相比Label Encoding +Logistic Regression 有明显提升，但仍然低于one-hot encoding
分析原因包括：
1.当前实验仅使用前100000条样本，数据规模较小
2.LightGBM参数采用默认配置，尚未进行调参
3.未进行Feature Engineering
4.当前类别特征编码方式仍为label encoding，尚未采用更适合树模型的类别处理方式
#### 6.2.1 LightGBM 调参
主要是对以下参数进行调参
| num_leaves (控制树的复杂度)| max_depth（限制树深度） | learning_rate（每颗树贡献大小） | n_estimators（树的数量） | AUC | LogLoss |训练时间 |
| 31 | -1 | 0.05 | 1000 | 0.742 | 0.407 | 1.37sec |

·调num_leaves
| num_leaves |   AUC | LogLoss |训练时间|

| 15 | 0.741 | 0.407|0.96sec|
| 31 | 0.742 | 0.407|1.37sec|
| 63 | 0.743 | 0.409|2.07sec|
| 50 | 0.734 | 0.407|3.80sec |

### 6.3LR+One-Hot Encoding + Time Feature
新增时间特征并没有提供到有用的新信息，这叫做特征冗余feature redundancy
在这里面，我的baseline主要是输入hour等标签，而时间特征版本是把hour标签拆开了
Avazu原始hour字段已经包含日期和小时信息，因此拆分后的时间特征没有提供明显额外信息。同时，由于实验仅仅只有10万条样本，时间维度的变化规律可能不足以显著影响CTR预测


### 6.4LR+Feature Crossing
-接下来为什么要做特征交叉呢？
-因为我们已经进入了CTR特征工程最核心的部分，时间特征解决的是：什么时候发生，而CTR更关心：什么用户，在什么环境下、看到了什么广告？
所以我接下来打算做交叉特征
| 模型             | 新增特征 | AUC |Logloss|
| -------------- | ---- | --- |
| LR baseline    | 无      |0.7697317|0.3945598|
| LR+device_app  | 1个交叉 |0.7697398|0.394564|
| LR+device_site | 2个交叉 |0.7697416|0.394563|
| LR+hour_device | 3个交叉 |0.7697423|0.394562|
| LR+hour_device | 5个交叉 |0.7684498|0.395669|

结论：再加入人工交叉特征后模型指标基本保持稳定，没有观察到显著提升
分析：首先baseline就不是一个简单的模型，one-hot lr已经学习了。其次，目前的数据量太小了，目前的数据是10万条数据，而avazu原始是有4000万条数据。
而交叉特征什么时候更容易体现呢？通常是，模型越大模型越容易发现（eg：某种设备+某种广告+某种环境）。而十万数据里面，很多组合可能出现的次数太少了，说明有效的二组合数很少。
再者，可能选择的交叉特征不是最有用的信息量
说明简单的人工交叉特征没有显著提升，因此进一步学习能够自动建模特征交互关系的FM模型。

本实验尝试加入device、App、site等人工交叉特征，希望增强模型对特征组合关系的建模能力。实验结果显示AUC和LogLoss基本保持稳定，说明简单人工交叉特征在当前数据规模下没有带来明显收益。同时，这也说明了传统LR模型在复杂特征交互建模上的局限，为后续引入FM模型提供了动机。


### 6.5为什么之前做feature crossing没有什么明显收益，但是FM有提升
因为少量人工交叉只能覆盖预先指定的特征组合，而FM通过低维隐向量自动建模不同字段间的二阶交叉，在不显式枚举所有交叉组合的情况下获得了更好的排序性能。

### 6.6 FM baseline分析
在1000kAvazu数据、最多训练5个epoch的条件下，embedding_dim=32获得最佳验证AUC和logloss，但是其在第五个epoch就出现了明显过拟合。而dim8和16的性能略低，但是在第五个epoch时仍然保持改善趋势。下一步，加入early stopping进行研究，也就是再加入一个计数器。
可以说：我们在实现FM的同时，研究了embedding capacity对CTR prediction泛化能力的影响

加入计时器后发现，dim越大，best epoch 越小，说明：模型容量越来越大，因此模型收敛得越来越快
随着embedding dimension增大，FM获得更强的特征交互表示能力并更快收敛，但是模型容量增加也导致其更早出现过拟合。embedding dimension = 32在第4个epoch获得更加验证性能，随后验证AUC持续下降。但是，并不能说明32显著优于8和16.

### 6.6 FM dataset scale 分析
数据从100k增长到500k为FM带来了明显收益；进一步增加到1M后性能基本饱和，auc未继续提升，而logloss仅仅小幅改善，表现出明显的边际收益递减。相对来说，500k在性能、训练成本和模型复杂度之间取得了更好的平衡，但这三者是各自使用了不同的80/20vlidation set，因此这三组auc还不能作为最严格的最终对比结果
接下来把实验升级为：固定同一份validation set，只改变training set。

### 6.7 FM Fixed Validation
固定validation set的实验结果发现随着训练数据从100k增加到1M，FM的泛化性能持续、稳定提升
从AUC 0.7598 到 0.7914，说明FM依赖embedding学习二阶交互的模型，非常受益于更多的训练样本
从原理上来说，更多的样本，embedding学习得更加稳定，同时不同的组合会被观察得更多，二阶交互更加可靠，从而AUC提高。
即FM对数据规模具有明显敏感性，在更大规模数据下能够更加充分地学习稀疏类别特征之间的交互关系

从500k到1M，AUC仍然在增加，但是带来的受益开始下降，即出现了明显的diminishing returns边际收益递减
从best epoch 3 到 2 到1，说明随着单个epoch中可用训练样本增加，模型在更少的epoch内即可达到最佳验证性能



## 7.结果分析
本实验实验AUC和LogLoss作为主要评估指标，AUC用于衡量模型对点击样本和未点击样本的排序能力，LogLoss用于衡量模型预测概率与真实标签之间的差距。

## 8.当前局限
当前版本仍存在以下局限：
1. LR 的 Label Encoding 会给无序类别特征引入人为大小关系；FM、Wide & Deep、DeepFM 使用全局 Feature ID 与 Embedding，不将 ID 数值大小直接作为连续特征。
2. 当前最大训练规模为 1M，仍只是 Avazu 全量数据的一部分，结论不能直接代表全量训练表现。
3. 当前 Wide & Deep 的 Wide 分支只包含一阶稀疏权重，尚未加入人工交叉特征；后续应通过独立消融实验评估交叉特征收益。
4. 当前实验采用固定随机分层验证集，尚未补充按时间切分的分布外验证和多随机种子置信区间。
5. 当前已完成 LR、LightGBM、FM、Wide & Deep、DeepFM、DCN-V2；尚未加入 DIN 等序列兴趣模型，也未验证低秩或 Mixture-of-Experts 版 DCN-V2。

## 9. FM 与 DeepFM 统一对比实验（2026-10-26）

已新增 `src/avazu_ctr/models/deepfm.py`、统一实验入口 `scripts/run_benchmark.py` 和端到端测试 `tests/test_ctr_smoke.py`。两种模型共享相同数据划分、特征映射、训练配置及 AUC/LogLoss 口径。实际 100k/20k CPU 实验中，FM 的 AUC/LogLoss 为 0.777793/0.389022，DeepFM 为 0.754594/0.402941。详细配置、逐轮指标、图表、日志和局限性见 `results/fm_deepfm_100k_20261026/EXPERIMENT_REPORT.md`。

## 10. 固定验证集数据规模实验（2026-10-26）

固定同一份 200k 验证集，使用嵌套的 100k、500k、1M 训练集完成 FM/DeepFM 对比。AUC 分别为：FM 0.761517/0.781580/0.795620，DeepFM 0.756373/0.778196/0.794232。完整结果见 `results/scale_fixed_val_20261026/SCALE_EXPERIMENT_REPORT.md`。同时在固定 100k/200k 划分完成四档 DeepFM 容量调优，原 baseline 配置最优，详见 `results/deepfm_tuning_100k_20261026/TUNING_REPORT.md`。

## 11. Wide & Deep 模型

项目新增 `src/avazu_ctr/models/wide_deep.py`，并将 Wide & Deep 接入统一实验入口 `scripts/run_benchmark.py`、固定验证集规模实验 `scripts/run_scale_experiment.py` 和端到端 Smoke Test。

当前实现由两部分组成：

- Wide 分支：通过 `nn.Embedding(num_features, 1)` 为每个全局 Feature ID 学习一阶线性权重。
- Deep 分支：将 22 个类别字段映射为低维 Embedding，拼接后输入 MLP 学习非线性高阶关系。
- 最终 Logit：`bias + wide_logit + deep_logit`，训练时直接使用 `BCEWithLogitsLoss`。

为了保证 FM、Wide & Deep、DeepFM 的公平比较，当前 Wide 分支没有额外加入人工交叉特征，三种模型共享相同数据划分、全局特征映射、随机种子、优化器、Early Stopping、AUC 和 LogLoss 口径。因此当前模型应理解为“稀疏线性 Wide + Embedding MLP Deep”基线。后续如增加 `device_id × app_id` 等人工交叉，需要作为独立消融实验记录，不能与无额外特征的模型直接混淆。

运行统一小规模实验：

```powershell
..\.venv\Scripts\python.exe scripts/run_benchmark.py --train-size 100000 --val-size 20000 --output-dir results\fm_wide_deep_deepfm_100k
```

运行固定 200k 验证集的数据规模实验：

```powershell
..\.venv\Scripts\python.exe scripts/run_scale_experiment.py --train-sizes 100000 500000 1000000 --val-size 200000 --output-dir results\scale_with_wide_deep
```

### 11.1 Wide & Deep 100k 基准实验结果

已在2026-12-10实际完成统一的100k训练集、20k验证集基准实验，最佳模型统一按最低验证 LogLoss 选择：

| 模型 | 最佳 Epoch | AUC | LogLoss |
|---|---:|---:|---:|
| FM | 4 | **0.777793** | **0.389022** |
| Wide & Deep | 1 | 0.757182 | 0.401826 |
| DeepFM | 1 | 0.754870 | 0.403115 |

Wide & Deep 在第1轮达到最佳验证表现，随后训练损失持续下降，但验证 AUC 和 LogLoss 均明显恶化，说明当前100k数据规模下存在过拟合。Wide & Deep 的最佳表现略优于 DeepFM，但仍低于 FM；这一结论只适用于当前数据规模、随机种子和无人工交叉配置，不能直接外推到更大训练集。

完整配置、逐轮指标、图表和分析见 `results/fm_wide_deep_deepfm_100k_20261210/EXPERIMENT_REPORT.md`。

### 11.2 Wide & Deep 固定验证集数据规模实验

已在固定200k验证集、嵌套的100k/500k/1M训练子集上实际完成FM、Wide & Deep、DeepFM统一对比：

| 训练规模 | FM AUC / LogLoss | Wide & Deep AUC / LogLoss | DeepFM AUC / LogLoss |
|---:|---:|---:|---:|
| 100k | **0.761517 / 0.378869** | 0.754953 / 0.380401 | 0.756373 / 0.379236 |
| 500k | **0.781580 / 0.365791** | 0.777515 / 0.367809 | 0.778196 / 0.367304 |
| 1M | **0.795620 / 0.357865** | 0.793840 / 0.358512 | 0.794232 / 0.358204 |

Wide & Deep的AUC由0.754953提升至0.793840，与FM的AUC差距由0.006564缩小至0.001781，说明其排序能力随训练规模增加逐步接近FM。LogLoss差距在500k时短暂扩大，1M时缩小至0.000647，因此概率质量并非全过程单调接近。三个规模下Wide & Deep均略低于DeepFM，但1M时两者AUC仅相差0.000392。

完整逐轮结果、趋势图、配置和局限性见 `results/scale_three_models_fixed_val_20261210/SCALE_EXPERIMENT_REPORT.md`。

### 11.3 Wide分支人工交叉消融

固定同一100k训练子集和200k验证集，将5组预注册交叉只输入Wide线性分支，Deep分支始终保持原始22字段。按0/1/3/5组交叉进行消融：

| 分组 | AUC | LogLoss | 结论 |
|---|---:|---:|---|
| 无交叉 | 0.754953 | 0.380401 | 基线 |
| 1组交叉 | 0.753033 | 0.381523 | 两项均下降 |
| 3组交叉 | 0.754445 | 0.380227 | LogLoss微升，AUC下降 |
| 5组交叉 | **0.755726** | **0.379578** | 两项均改善 |

5组交叉相对基线AUC提升0.000773、LogLoss下降0.000823，参数量仅增加约0.20%，但收益幅度较小，尚不能证明跨随机种子稳定。单组交叉反而恶化，说明人工交叉依赖具体组合，并非数量越多越好。完整报告见`results/wide_cross_ablation_100k_20261210/CROSS_ABLATION_REPORT.md`。

## 12. DCN-V2 固定验证集规模实验（2026-12-11）

项目新增 `src/avazu_ctr/models/dcn_v2.py`，实现 3 层全秩 Cross Network 与 128/64 MLP 并行的 DCN-V2，并接入统一实验入口、固定验证集规模实验及独立 Smoke Test。模型已实际验证前向传播、反向传播、Loss、AUC、LogLoss、Checkpoint 保存与加载。

固定同一份 200k 验证集和 1M 训练池，四模型真实结果如下：

| 训练规模 | FM AUC / LogLoss | Wide & Deep AUC / LogLoss | DeepFM AUC / LogLoss | DCN-V2 AUC / LogLoss |
|---:|---:|---:|---:|---:|
| 100k | **0.761517 / 0.378869** | 0.754953 / 0.380401 | 0.756373 / 0.379236 | 0.754539 / 0.379850 |
| 500k | **0.781580 / 0.365791** | 0.777515 / 0.367809 | 0.778196 / 0.367304 | 0.777520 / 0.367819 |
| 1M | **0.795620 / 0.357865** | 0.793840 / 0.358512 | 0.794232 / 0.358204 | 0.792780 / 0.359162 |

DCN-V2 的 AUC 从 0.754539 提升至 0.792780，与 FM 的差距由 0.006978 缩小至 0.002840，但三个规模下均未超过 FM 或 DeepFM。500k 和 1M 时最佳结果均出现在第 1 轮，随后训练 Loss 下降而验证指标明显恶化，说明当前全秩 DCN-V2 容量偏大、收敛快且容易过拟合。完整配置、逐轮指标、日志和局限性见 `results/dcn_v2_scale_fixed_val_20261211/DCN_V2_EXPERIMENT_REPORT.md`。
