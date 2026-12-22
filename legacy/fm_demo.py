import torch
import torch.nn as nn

#为了让每次运行结果尽量一致，设置 随机种子
torch.manual_seed(42)
class FM(nn.Module):
    def __init__(self,n_features,k):
        super().__init__()
        #全局偏置w0
        self.bias = nn.Parameter(torch.zeros(1))
        #一阶权重wi
        self.linear_weight = nn.Parameter(torch.zeros(n_features))
        #每个feature的隐向量vi
        self.v = nn.Parameter(torch.randn(n_features,k) * 0.01)
    def forward(self,x):
        #一阶线性部分
        linear_part = torch.sum(x * self.linear_weight,dim = 1)
        #二阶部分
        xv = torch.matmul(x,self.v)
        xv_square = xv ** 2
        x_square = x **2
        v_square = self.v **2
        square_xv = torch.matmul(x_square,v_square)
        interaction_part = 0.5 * torch.sum(xv_square - square_xv,dim = 1)
        #输出点击概率logits
        output = self.bias + linear_part + interaction_part
        return output

#创建FM模型，特征数为4，隐向量维度为3
model  = FM(n_features =4,k = 3)
#给V一个固定值，方便验证计算结果
with torch.no_grad():
    model.v.copy_(
        torch.tensor([
            [1., 2., 0.],
            [1., 1., 0.],
            [3., 4., 0.],
            [2., 2., 0.]
        ])
    )
#toy data
x = torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,1.]])
#加入真实标签Y
y = torch.tensor([1.,0.])
#定义Loss(output是logits，所以使用BCEWithLogitsLoss)(不要自己写sigmoid再用BCELoss，因为BCEWithLogitsLoss内部已经包含了sigmoid)
criterion = nn.BCEWithLogitsLoss()
#定义优化器
optimizer = torch.optim.Adam(model.parameters(),lr = 0.01)
#开始训练
epochs = 200
for epoch in range(epochs):
    #前向传播
    logits = model(x)
    #计算Loss
    loss = criterion(logits,y)
    #梯度清零
    optimizer.zero_grad()
    #反向传播（根据预测误差，自动计算每一个参数应该往哪个方向调整）
    loss.backward()
    #更新参数
    optimizer.step()
    #每20个 epoch打印一次
    if epoch % 20 == 0:
        probability = torch.sigmoid(logits)
        print(f"Epoch {epoch:3d}"
              f"| Loss: {loss.item():.4f}"
              f"| Probability: {probability.detach().numpy()}"
              )


#训练结束后看最终预测
with torch.no_grad():
    logits = model(x)
    probability = torch.sigmoid(logits)
    print("\n最终 logits:")
    print(logits)
    print("\n最终点击概率:")
    print(probability)

    print("\n最终一阶权重:")
    print(model.linear_weight)

    print("\n最终 V:")
    print(model.v)

# output = model(x)
# print(output)
# print("X shape：",x.shape)
# print("V shape:",model.v.shape)
# xv = torch.matmul(x,model.v)

# print("xv shape:",xv.shape)
# print("xv:",xv)
