#训练流程
#首先我的数据是22个类别特征，第一步先one-hot编码，第二步embedding每个feature，第三步计算所有feature pair，第四步预测点击概率 第五步计算loss
#面试官追问问题
#q1:FM为什么比LR强？
#因为FM增加了二阶特征交互能力，通过隐向量表示特征之间的关系，而LR只能学习单个特征权重
#q2：为什么不用直接构造二阶特征？
#因为显式交叉会导致特征空间指数增长，而FM通过低维向量分解交互矩阵，降低参数规模
#q3:FM的缺点？
#FM只能够学习二阶交互，不能学习二阶以上的高阶交互特征，而后所以出现了DFM\DCN\DIN\Transformer等推荐模型
#q4：你的Avazu项目接下来打算怎么做FM？
#目前我的路线是one hot lr  auc = 0.7697，下一步实现FM，尝试embedding特征，计算二阶交互，预测点击概率，计算loss，评估模型性能

#面试总结
#FM是一种针对稀疏高维数据设计的特征交互模型。它在LR的基础上加入二阶特征交互，通过为每个特征学习一个低维隐向量，并使用向量内积表示特征之间的关系，从而避免了人工构造大量交叉特征。在CTR预测和推荐系统当中，FM能够有效捕获用户、广告、上下文之间的隐式关系，是从传统机器学习CTR模型走向深度推荐模型的而重要基础
#其实DEEP FM 的本质就是FM负责低阶显式交互、DNN负责高阶隐式交互，最后将两者的输出拼接在一起，经过一个全连接层输出点击概率

#第二课：从FM公式到代码
import torch
import torch.nn as nn
class FM(nn.Module):
    def __init__(self,n_features,k):
        super().__init__()
        #全局偏置w0
        self.bias = nn.Parameter(torch.zeros(1))
        #一阶权重wi
        self.linear_weight = nn.Parameter(torhc.zeros(n_features))
        #每个feature的隐向量vi
        self.v = nn.Parameter(torch.randn(n_features,k) * 0.01)
    def forward(self,x):
        #一阶线性部分
        linear_part = torch.sum(x * self.inear_weight,dim = 1)
        #二阶部分
        xv = torch.matuml(x,self.v)
        xv_square = xv ** 2
        x_square = x **2
        v_square = self.v **2
        square_xv = torch.matuml(x_square,v_square)
        interaction_part = 0.5 * torch.sum(xv_square - square_xv,dim = 1)
        #输出点击概率
        output = self.bias + linear_part + interaction_part
        return output
