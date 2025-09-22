import torch

#设置一维张量
tensor = torch.arange(12)
print(tensor)
print(tensor.shape)

# #张量扩维（1代表按列扩维）→shape为12×1
tensor_dadd2_list = tensor.unsqueeze(1)
print(tensor_dadd2_list)
print(tensor_dadd2_list.shape)

#张量扩维（0代表按行扩维）→shape为1×12
tensor_dadd2_row = tensor.unsqueeze(0)
print(tensor_dadd2_row)
print(tensor_dadd2_row.shape)

#张量重组reshape 参数要积要满足数量大小 error：shape '[3, 3]' is invalid for input of size 12参数为3和3时乘积不为12报错
tensor_reshape = tensor.reshape(3,4)
print(tensor_reshape)
print(tensor_reshape.shape)

#特定张量
special_tensor = torch.tensor([[[1, 2, 3], [4, 5, 6]]])
print(special_tensor)
print(special_tensor.shape)

#张量间的计算（按对应元素位需要形状一样）
x = torch.tensor([1.0, 2, 3])
y = torch.tensor([4, 5, 6])
print(x + y)
print(x * y)
print(x / y)
print(x - y)
print(x ** y)
#形状不一样→np的广播机制 复制变成形状一样 容易出错
a = torch.arange(3).reshape((3,1))
b = torch.arange(2).reshape((1,2))
print(a)
print(b)
print(a + b)

#张量连结cat dim=0行合并，1列合并
x = torch.arange(12, dtype=torch.float32).reshape((3, 4))
y = torch.tensor([[1,2,3,4],[5,6,7,8],[9,10,11,12]])
X = torch.cat([x,y],dim=0)
print(X)
print(X.shape)
Y = torch.cat([x,y],dim=1)
print(Y)
print(Y.shape)

#逻辑运算符X==Y？生出含有True和False的矩阵

#求和sum产生只有一个元素的张量→标量
x=torch.tensor([1,2,3,4,5])
print(x.sum())

#转换为NP张量
X  = torch.randn(10, 10)
A = X.numpy()
B = torch.tensor(A)
print(type(A))
print(A)
print(type(B))
print(B)

