
import torch
from torch.optim import SGD
from torch.utils import data
from d2l import torch as d2l
from torch import nn

#生成数据集根据真实的w和b测算出features, labels
true_w = torch.tensor([2,3.4])
true_b = 4.2
#等同于labels = features * true_w + true_b + 噪声 矩阵式
#     labels = (true_w)转置 * features + true_b + 噪声  向量式
#        预测值(1000×1)=特征值(1000×3)*权重(3×1)+b+噪声
#features: 特征矩阵（1000个样本，每个样本的特征维度取决于true_w的维度）
#labels: 标签向量（1000个样本对应的目标值）
# d2l.synthetic_data针对于向量矩阵求值 要求w和b为float类型
features, labels = d2l.synthetic_data(true_w, true_b, 1000)
print(features.shape)
print(labels.shape)

#加载数据集
def load_array(data_arrays, batch_size, is_train=True):  #@save
    """构造一个PyTorch数据迭代器"""
    dataset = data.TensorDataset(*data_arrays)
    print('---------------------------------\n')
    print(type(dataset))
    return data.DataLoader(dataset, batch_size, shuffle=is_train)

#读取数据集
batch_size = 10
data_iter = load_array((features, labels), batch_size)
print('---------------------------------\n')
print(next(iter(data_iter)))
print('---------------------------------\n')

#定义模型
net = nn.Sequential(nn.Linear(2, 1))

#初始化→指定每个权重参数应该从均值为0、标准差为0.01的正态分布中随机采样， 偏置参数将初始化为零。
w = net[0].weight.data.normal_(0, 0.01)
b= net[0].bias.data.fill_(0)
print(w)
print(b)
print('---------------------------------\n')

#损失函数
loss = nn.MSELoss()

#优化器  lr为学习率
trainer = SGD(net.parameters(), lr=0.03)

#训练代码的内涵
# 初始参数 (w₀, b₀)
#     ↓
# 内部循环 (小批量训练)→分组计算
#     ↓
# 参数更新 (w₁, b₁) ← 通过 trainer.step() 更新
#     ↓
# 内部循环继续... (更多小批量)
#     ↓
# 参数更新 (w₂, b₂)
#     ↓
# ...
#     ↓
# 内部循环结束
#     ↓
# 使用当前参数 (wₙ, bₙ) 计算全局损失
num_epochs = 3

# 记录初始参数
initial_w = net[0].weight.data.clone()
initial_b = net[0].bias.data.clone()
print(f"初始参数: w = {initial_w}, b = {initial_b}")

for epoch in range(num_epochs):
    total_change = 0  # 记录这个epoch中参数变化的总和
    batch_count = 0  # 记录处理的批次数量
    for  (X, y) in (data_iter):
        # 记录更新前的参数
        w_before = net[0].weight.data.clone()
        b_before = net[0].bias.data.clone()

        l = loss(net(X) ,y)
        trainer.zero_grad()
        l.backward()
        trainer.step()

        # 记录更新后的参数
        w_after = net[0].weight.data.clone()
        b_after = net[0].bias.data.clone()

        # 计算参数变化量
        w_change = torch.abs(w_before - w_after).sum().item()
        b_change = torch.abs(b_before - b_after).item()
        total_change += w_change + b_change
        batch_count += 1
    l = loss(net(features), labels)
    print('---------------------------------\n')
    print(f'epoch {epoch + 1}, loss {l:f}')
    print('---------------------------------\n')


    # 计算平均变化
    avg_change = total_change / batch_count if batch_count > 0 else 0
    print(f"Epoch {epoch + 1} 完成, 参数平均变化: {avg_change:.8f}")
    print("-" * 50)

    # 最终参数与初始参数比较
    final_w = net[0].weight.data
    final_b = net[0].bias.data
    w_total_change = torch.abs(initial_w - final_w).sum().item()
    b_total_change = torch.abs(initial_b - final_b).item()

    print(f"训练完成:")
    print(f"  权重总变化: {w_total_change:.6f}")
    print(f"  偏置总变化: {b_total_change:.6f}")
    print(f"  初始参数: w = {initial_w}, b = {initial_b.item():.4f}")
    print(f"  最终参数: w = {final_w}, b = {final_b.item():.4f}")
    print(f"  真实参数: w = {true_w}, b = {true_b}")

#误差偏差
print('---------------------------------\n')
print('真实值：')
print(true_w , true_b)
w = net[0].weight.data
print('学习值：')
print(w , b)
b = net[0].bias.data
