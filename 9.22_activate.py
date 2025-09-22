import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 设置超参数
batch_size = 256
learning_rate = 0.1
num_epochs = 10
num_inputs = 784
num_outputs = 10
num_hidden = 256

# 加载数据
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 本模型：输入→隐藏层1→隐藏层2→输出
# 定义模型
net = nn.Sequential(nn.Flatten(),
                    nn.Linear(784, num_hidden),
                    nn.ReLU(), nn.Linear(num_hidden, num_hidden),
                    nn.ReLU(),
                    nn.Linear(num_hidden, 10)
                    )


# 初始化权重,y=xw+b 用于得出输入所对应的输出
def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)
net.apply(init_weights)


# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate)


# 训练模型
train_losses = []
train_accs = []
test_accs = []


for epoch in range(num_epochs):
    # 训练阶段
    net.train()  ## 将模型设置为训练模式，这会启用dropout和batch normalization等层的训练特定行为
    running_loss = 0.0  # 用于累计一个epoch内的损失
    correct = 0  # 累计正确预测的样本数
    total = 0  # 累计总样本数
    for images, labels in train_loader:
        # 前向传播
        outputs = net(images)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 累计当前batch的损失
        running_loss += loss.item()
        # 获取预测结果：找到输出中最大值的索引作为预测类别
        _, predicted = torch.max(outputs.data, 1)
        # 更新总样本数
        total += labels.size(0)
        # 更新正确预测的样本数
        correct += (predicted == labels).sum().item()

    print(total)
    print('------------------------------')
    print(correct)
    print('------------------------------')
    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct / total
    # 记录当前epoch的训练损失和准确率，用于后续可视化
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # 测试阶段
    net.eval()  # 将模型设置为评估模式，这会禁用dropout和batch normalization等层的训练特定行为
    correct = 0
    total = 0
    with torch.no_grad():  # 禁用梯度计算，节省计算资源并防止在测试时更新模型
        for images, labels in test_loader:
            outputs = net(images)
            # _表示此值我们不关心
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            # 计算当前批次中正确预测的样本数量。
            correct += (predicted == labels).sum().item()

    test_acc = 100 * correct / total
    test_accs.append(test_acc)

    print(
        f'Epoch [{epoch + 1}/{num_epochs}], Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')

import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# 绘制训练曲线
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs + 1), train_accs, label='Train Acc')
plt.plot(range(1, num_epochs + 1), test_accs, label='Test Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.show()
plt.pause(1)
