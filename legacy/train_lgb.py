import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import LabelEncoder
import time
from lightgbm import LGBMClassifier

#1.璇诲彇鏁版嵁
path = r"train/train.gz"
df = pd.read_csv(path,compression="gzip",nrows=100000)

#2.瀹氫箟鏍囩鍜岀壒寰?
target = "click"
cat_cols = [
    "hour", "C1", "banner_pos", "site_id", "site_domain",
    "site_category", "app_id", "app_domain", "app_category",
    "device_id", "device_ip", "device_model", "device_type",
    "device_conn_type", "C14", "C15", "C16", "C17",
    "C18", "C19", "C20", "C21"
]

x = df[cat_cols].copy()
y = df[target]

#3.缂哄け鍊煎鐞?
x = x.fillna("missing")

#4.绫诲埆鐗瑰緛缂栫爜
for col in cat_cols:
    le = LabelEncoder()
    x[col] = le.fit_transform(x[col].astype(str))

#5.鍒掑垎璁粌闆嗗拰娴嬭瘯闆?
x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state = 42,
    stratify = y
)

#6.璁粌lightgbm baseline
model = LGBMClassifier(
    objective="binary",
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=50,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    max_depth=-1
)
start_time = time.time()
model.fit(x_train,y_train)
end_time = time.time()


train_time = end_time - start_time
print("Training time:", round(train_time, 2), "seconds")
#7.棰勬祴鐐瑰嚮姒傜巼
y_pred = model.predict_proba(x_test)[:,1]

#8.棰勪及妯″瀷
auc = roc_auc_score(y_test,y_pred)
loss = log_loss(y_test,y_pred)

print("AUC:",auc)
print("LogLoss:",loss)
