import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

#定义数据路径
DATA_PATH = r"kaggle点击率预测-预测移动广告是否会被点击\train.gz"

#定义数据规模
NROWS = 100000
TARGET = "click"
UNK_TOKEN = "_UNK_"

CAT_COLS = [
    "hour",
    "C1",
    "banner_pos",
    "site_id",
    "site_domain",
    "site_category",
    "app_id",
    "app_domain",
    "app_category",
    "device_id",
    "device_ip",
    "device_model",
    "device_type",
    "device_conn_type",
    "C14",
    "C15",
    "C16",
    "C17",
    "C18",
    "C19",
    "C20",
    "C21"
]

#真正读取Avazu数据
df = pd.read_csv(DATA_PATH, compression= "gzip",nrows=NROWS)
#只取我们真正需要的列
df = df[CAT_COLS+[TARGET]].copy()
#处理类别特征
df[CAT_COLS] = df[CAT_COLS].fillna("missing")
#处理字段
df[CAT_COLS] = df[CAT_COLS].astype(str)
#划分训练集和验证集
train_df, valid_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify = df[TARGET]
    )
#重置索引
train_df = train_df.reset_index(drop=True)
valid_df = valid_df.reset_index(drop=True)
# #最后先打印检查
# print("Train shape:",train_df.shape)
# print("Validation shape:",valid_df.shape)

# print("Train CTR:",train_df[TARGET].mean())
# print("Validation CTR:",valid_df[TARGET].mean())

# print("\nFirst sample:")
# print(train_df.iloc[0])

#接下来进入FM数据准备里的最关键一步：把每个类别值转换成唯一的Global Feature ID
#6.建立类别 → Global Feature ID 映射表，先创建保存映射的字典
feature_maps = {}
#创建offset
offset = 0
#理解成下一个字段应该从哪个ID开始编号
#遍历所有字段
for col in CAT_COLS:
    #获取当前字段的所有类别值,只在train里面取类别，不能偷偷看validation里面的类别
    unique_values = train_df[col].unique()
    #给每个字段预留UNK
    col_map = {UNK_TOKEN:offset}
    offset += 1
    #给每个真实类别分配ID
    for value in unique_values:
        col_map[value] = offset
        offset += 1
    #把当前字段的映射表保存到feature_maps里
    feature_maps[col] = col_map
num_features = offset
#打印检查
print("\nNumber of fields:",len(CAT_COLS))
print("Total number of features:",num_features)
print("\nsite_id mapping sample:")
site_map = feature_maps["site_id"]
print(list(site_map.items())[:10])
print("\napp_id mapping example:")

app_map = feature_maps["app_id"]

print(list(app_map.items())[:10])

#接下来将22个原始类别字段转换成22个Global Feature ID字段
#开始写encode_row
#先将一条样本编码成Global Feature ID
def encode_row(row):
#创建一个列表
    feature_ids = []
    for col in CAT_COLS:
        #取这一行当前字段的值
        value = row[col]
        #拿到当前field的映射表
        col_map = feature_maps[col]
        #找到Global Feature ID，如果没有找到，就返回UNK的ID
        feature_id = col_map.get(
            value,
            col_map[UNK_TOKEN]
        )
        #把id放进列表
        feature_ids.append(feature_id)
    return feature_ids

#开始定义dataset类
class AvazuFMDataset(Dataset):
    def __init__(self, df, feature_maps, cat_cols, target):
        #self.xxx的意思是把传进来的东西保存到这个Dataset的对象里面
        self.df = df
        self.feature_maps = feature_maps
        self.cat_cols = cat_cols
        self.target = target
    def __len__(self):
        #返回这个数据集一共有多少条数据
        return len(self.df)
    def __getitem__(self, idx):
        #这是整个Dataset最关键的函数，返回指定内容
        row = self.df.iloc[idx]
        #编码成Global Feature ID
        feature_ids = []
        for col in self.cat_cols:
            value = row[col]
            col_map = self.feature_maps[col]
            feature_id = col_map.get(
                value,
                col_map[UNK_TOKEN]
            )
            feature_ids.append(feature_id)
        #取标签x
        x = torch.tensor(feature_ids, dtype=torch.long)
        #为什么是long呢，因为要求输出必须是整数索引
        #取标签y,为什么不是long呢，因为后面输出需要浮点数
        y = torch.tensor(row[self.target], dtype=torch.float32)
        return x, y
#在类的下面创建train_dataset
train_dataset = AvazuFMDataset(
    train_df,
    feature_maps,
    CAT_COLS,
    TARGET
)

#再创建val_dataset
val_dataset = AvazuFMDataset(
    valid_df,
    feature_maps,
    CAT_COLS,
    TARGET
)

#检查长度
print("\nTrain dataset length:",len(train_dataset))
print("\nValidation dataset length:",len(val_dataset))

#真正测试dataset[0]
x,y = train_dataset[0]

print("\nFirst encoded sample x:")
print(x)

print("\nx shape:")
print(x.shape)

print("\nx dtype:")
print(x.dtype)

print("\nlabel y:")
print(y)

print("\ny dtype:")
print(y.dtype)





sample_row = train_df.iloc[0]
encoded_sample = encode_row(sample_row)
print("\nOriginal sample:")
print(sample_row[CAT_COLS])
print("\nEncoded sample:")
print(encoded_sample)
#再检查长度
print("\nNumber of encoded fields:")
print(len(encoded_sample))
#接下来，把原始值和编码ID 一一对应打印出来
print("\nField encoding details:")
for col,feature_id in zip(
    CAT_COLS,
    encoded_sample
):
    print(f"{col:20s}"
          f"{sample_row[col]:15s}"
          f"->{feature_id}")
