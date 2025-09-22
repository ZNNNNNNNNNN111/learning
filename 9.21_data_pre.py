import os
import torch
import pandas as pd
os.makedirs(os.path.join('..','dataset'),exist_ok=True)
data_file = os.path.join('..','dataset','house_tiny.csv')
with open(data_file,'w') as f:
    # “NaN” 项代表缺失值。为了处理缺失的数据，典型的方法包括 插值 和 删除
    # 其中插值用替代值代替缺失值。而删除则忽略缺失值。在这里，我们将考虑插值。
    f.write('NomRooms,Aller,Price\n') #列名
    f.write('NA,Pave,127500\n') #每行表示一个数据样本
    f.write('2,NA,106000\n')
    f.write('4,NA,178100\n')
    f.write('NA,NA,140000\n')
data = pd.read_csv(data_file)
print(data)

#处理NA值
print('1`````````````````````````````````')
#每列NA数
print(data.isnull().sum())
print('2`````````````````````````````````')
#每个数是否为NA
print(data.isnull())
print('3`````````````````````````````````')
#删除行NA的行
print(data.dropna())
print('4`````````````````````````````````')
#删除行NA的列,axis默认0，0行1列
print(data.dropna(axis= 1))
print('5`````````````````````````````````')
#删除全是NA的行how = any表示只有，=all表示全都是NA才删除
print(data.dropna(how = 'all'))
print('6`````````````````````````````````')
#保留NA数小于2的行
print(data.dropna(thresh = 2))
print('7`````````````````````````````````')
#删除某列含有NA的行
print(data.dropna( subset = ['Price']))
print('8`````````````````````````````````')

#插值
inputs,outputs = data.iloc[:,0:2],data.iloc[:,2]
inputs = inputs.fillna(inputs.mean(numeric_only=True))
print(inputs)

#不加dtype会把NA是为False，将aller的所有情况以01表示 dummy_na表示NA列是否显示
inputs = pd.get_dummies(inputs,dummy_na=True,dtype=int)
print(inputs)
#转换成张量
tensor_in, tensor_out = torch.tensor(inputs.values), torch.tensor(outputs.values)
print(tensor_in)
print(tensor_out)