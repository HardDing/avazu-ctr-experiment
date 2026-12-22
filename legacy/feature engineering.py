#特征清洗basic method

#不能处理null
#1.填固定值
df["device"] = df["device"].fillna("missing")
#2.填均值
df["age"] = df["age"].fillna(df["age"].mean())

#数值特征处理
#标准化standardization，常用于神经网络，svm，lr，原始数据相差太大
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X["salary"] = scaler.fit_transform(X[["salary"]])
#归一化Normalization，常用于距离度量的算法，原始数据相差太大，变成0-1之间
from sklearnpreprocessing import MinMaxScaler
scaler = MinMaxScaler()
X = scaler.fit_transform(X)


#类别特征处理（CTR最重要），推荐系统大量都是类别数据
#机器不能直接输入的，所以需要编码

#Label Encoding
#eg，iphone -> 0 android -> 1 windows -> 2
from sklearn.preprocessing  import LabelEncoder
le = LabelEncoder()
df["device"] = le.fit_transform(df["device"])
#不过这个容易让模型误以为iphone < android < windows，导致模型学习到错误的关系
# One-hot Encoding
# eg，iphone -> 1 0 0 android -> 0 1 0 windows -> 0 0 1
from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder()
X = encoder.fit_transform(X[["device"]])
#优点：符合类别特征 缺点：维度爆炸

#时间特征工程
#时间通常包含隐藏信息
df["time"] = pd.to_datetime(df["time"])
df["hour"] = df["time"].dt.hour
df["weekday"] = (df["time"].dt.weekday)
df["is_weekend"] = (df["weekday"] >= 5).astype(int)

#特征交叉feature crossing
df["hour_weekday"] = df["hour"] * 10 + df["weekday"]

#统计特征
df["hour_count"] = df.groupby("hour")["hour"].transform("count")
#工业通常：过去数据统计+预测未来数据

#特征选择
#不是所有特征都对模型有用，特征选择可以去掉无用特征，减少过拟合，提高模型泛化能力
#1.删除低信息特征
df = df.drop(columns=["country"])

#2.相关性分析
df.corr()

#3.模型重要性，查看哪些特征对模型有用

#在Avazu项目中，可以先做时间特征、再做类别交叉
