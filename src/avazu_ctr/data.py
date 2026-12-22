#dataset只负责数据处理部分
import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split



#定义数据规模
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


def build_feature_maps(train_df,cat_cols,unk_token):
#接下来进入FM数据准备里的最关键一步：把每个类别值转换成唯一的Global Feature ID
    #6.建立类别 → Global Feature ID 映射表，先创建保存映射的字典
    feature_maps = {}
    #创建offset
    offset = 0
    #理解成下一个字段应该从哪个ID开始编号
    #遍历所有字段
    for col in cat_cols:
        #获取当前字段的所有类别值,只在train里面取类别，不能偷偷看validation里面的类别
        unique_values = train_df[col].unique()
        #给每个字段预留UNK
        col_map = {unk_token:offset}
        offset += 1
        #给每个真实类别分配ID
        for value in unique_values:
            col_map[value] = offset
            offset += 1
        #把当前字段的映射表保存到feature_maps里
        feature_maps[col] = col_map
    num_features = offset
    return feature_maps, num_features

#开始定义dataset类
class AvazuFMDataset(Dataset):
    def __init__(self, df, feature_maps, cat_cols, target,unk_token):
        #用于存储每一列编码后的结果
        encoded_columns = []
        #一次性编码所有类别字段
        for col in cat_cols:
            col_map = feature_maps[col]
            unk_id  =col_map[unk_token]
            #当前这一整列做category → Global Feature ID
            encoded_col = (
                df[col]
                .map(col_map)
                .fillna(unk_id)
                .astype(np.int64)
                .to_numpy()
            )
            encoded_columns.append(
                encoded_col
            )
        #拼成[num_samples,num_fields]
        x = np.stack(
            encoded_columns,
            axis= 1
        )
        #标签
        y = df[target].to_numpy(dtype = np.float32)

        #一次性转换成Tensor
        #self.xxx的意思是把传进来的东西保存到这个Dataset的对象里面
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
    def __len__(self):
        #返回这个数据集一共有多少条数据
        return len(self.y)
    def __getitem__(self, idx):
        #这是整个Dataset最关键的函数，返回指定内容
        return (
            self.x[idx],
            self.y[idx]
        )
#接下来写一个prepare_fm_data(),负责整个dataloader
def prepare_fm_data(data_path,nrows,batch_size):
    df = pd.read_csv(data_path, compression= "gzip",nrows=nrows)
    #只取我们真正需要的列
    df = df[CAT_COLS+[TARGET]].copy()
    #处理类别特征
    df[CAT_COLS] = df[CAT_COLS].fillna("missing")
    #处理字段
    df[CAT_COLS] = df[CAT_COLS].astype(str)
    ##划分训练集和验证集
    train_df, valid_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify = df[TARGET]
        )
    #重置索引
    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    #建立feature map
    feature_maps, num_features = (
        build_feature_maps(
        train_df,
        CAT_COLS,
        UNK_TOKEN
        )
        )
    #创建Dataset
    train_dataset = AvazuFMDataset(
        train_df,
        feature_maps,
        CAT_COLS,
        TARGET,
        UNK_TOKEN
    )
    val_dataset = AvazuFMDataset(
        valid_df,
        feature_maps,
        CAT_COLS,
        TARGET,
        UNK_TOKEN
    )
    #创建Dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )
    #最后返回所有东西
    return(train_loader,val_loader,num_features)
def load_fixed_split(
    data_path,
    max_train_size,
    val_size,
    seed,
):
    total = max_train_size + val_size
    frame = pd.read_csv(
        data_path,
        nrows=total,
        usecols=CAT_COLS + [TARGET],
    )

    if len(frame) < total:
        raise ValueError(
            f"Need {total:,} rows, found {len(frame):,}"
        )

    frame[CAT_COLS] = (
        frame[CAT_COLS]
        .fillna("missing")
        .astype(str)
    )

    train_pool, val_df = train_test_split(
        frame,
        test_size=val_size,
        random_state=seed,
        stratify=frame[TARGET],
    )

    train_pool = (
        train_pool
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    val_df = val_df.reset_index(drop=True)

    return train_pool, val_df
