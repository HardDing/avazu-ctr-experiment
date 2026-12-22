import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

#1.璇诲彇鏁版嵁
path = r"train/train.gz"
df = pd.read_csv(path,compression="gzip",nrows = 100000)

#2.瀹氫箟鏍囩鍜岀壒寰?
#2.1鍘熷鐗囨
# target = "click"
# cat_cols = ['hour','C1', 'banner_pos', 'site_id', 'site_domain',
#        'site_category', 'app_id', 'app_domain', 'app_category', 'device_id',
#        'device_ip', 'device_model', 'device_type', 'device_conn_type', 'C14',
#        'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21']


# #2.2鏃堕棿鐗瑰緛澶勭悊鐗囨

df["hour"] = df["hour"].astype(str)
# df["day"] = df["hour"].str[4:6].astype(int)
df["hour_of_day"] = (df["hour"].str[-2:].astype(int))
# df["weekday"] = pd.to_datetime("2014-10-"+df["day"].astype(str)).dt.weekday
# df["is_weekend"] = (df["weekday"] >= 5).astype(int)

# target = "click"
# cat_cols = ['hour',"day","hour_of_day","weekday","is_weekend",'C1', 'banner_pos', 'site_id', 'site_domain',
#        'site_category', 'app_id', 'app_domain', 'app_category', 'device_id',
#        'device_ip', 'device_model', 'device_type', 'device_conn_type', 'C14',
#        'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21']

#2.3浜ゅ弶鐗瑰緛feature crossing鐗囨
#绗竴涓氦鍙夌殑鏄痙evice_type * app_category
df["device_app"] = (df["device_type"].astype(str)+ "_" + df["app_category"].astype(str))
#绗簩涓氦鍙夌殑鏄澶囩被鍨嬩互鍙婅闂綉绔欑被鍨?
df["device_site"] = (df["device_type"].astype(str)+ "_" + df["site_category"].astype(str))
#绗笁涓氦鍙夌殑鏄椂闂村拰璁惧绫诲瀷
df["hour_device"] = (df["hour_of_day"].astype(str) + "_" +df["device_type"].astype(str))
#绗洓涓氦鍙?
df["device_model_app"] = (df["device_model"].astype(str) + "_" + df["app_category"].astype(str))

target = "click"
cat_cols = ['hour',"device_app","device_site","hour_of_day","hour_device","device_model_app",'C1', 'banner_pos', 'site_id', 'site_domain',
       'site_category', 'app_id', 'app_domain', 'app_category', 'device_id',
       'device_ip', 'device_model', 'device_type', 'device_conn_type', 'C14',
       'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21']

X = df[cat_cols].copy()
Y = df[target].copy()

#3.缂哄け鍊煎鐞?
X = X.fillna("missing")
print(X.shape)
#4.鍒掑垎璁粌闆嗗拰娴嬭瘯闆?
X_train,X_test,Y_train,Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

#5.one-hot encoding + logistic regression


preprocess = ColumnTransformer(
    transformers =[
        ("cat",OneHotEncoder(handle_unknown= "ignore"),cat_cols)
    ]
)

#鐢╤andle_unknown = "ignore"鏄祴璇曢泦濡傛灉鍑虹幇璁粌闆嗘病瑙佽繃鐨勬柊绫诲埆锛屼笉鎶ラ敊锛岀洿鎺ュ拷鐣?

model = Pipeline(
    steps=[
        ("preprocess",preprocess),
        ("lr",LogisticRegression(max_iter=1000,solver="saga",n_jobs=-1))
    ]
)

#6.璁粌妯″瀷
model.fit(X_train,Y_train)

#7.棰勬祴鐐瑰嚮姒傜巼
y_pred = model.predict_proba(X_test)[:,1]

#8.璇勪及妯″瀷
auc = roc_auc_score(Y_test,y_pred)
loss = log_loss(Y_test,y_pred)

print("AUC:",auc)
print("LogLoss:",loss)
