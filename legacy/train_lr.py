import pandas as pd
path = r"train/train.gz"
df = pd.read_csv(path,compression="gzip",nrows=100000)

# 绗竴闃舵锛岃緭鍑烘暟鎹鏍笺€佽〃鍓?琛屻€佽緭鍑虹偣鍑诲垪鐨勬暟鎹紝璁＄畻姣斾緥锛坣ormalize=true锛?
print(df.shape)
print(df.head())
print(df["click"].value_counts(normalize=True))

#绗簩闃舵锛氭鏌ヨ〃鏍兼湁鍝簺瀛楁銆佹瘡鍒楁暟鎹被鍨嬨€佹槸鍚︽湁缂哄け鍊?
print(df.columns)
print(df.info())
print(df.isnull().sum())

target = "click"
drop_cols = ["id",target]
cat_cols = ['hour', 'C1', 'banner_pos', 'site_id', 'site_domain',
       'site_category', 'app_id', 'app_domain', 'app_category', 'device_id',
       'device_ip', 'device_model', 'device_type', 'device_conn_type', 'C14',
       'C15', 'C16', 'C17', 'C18', 'C19', 'C20', 'C21']

#绗笁闃舵锛氱己澶卞€煎鐞?
df[cat_cols] = df[cat_cols].fillna("missing")

#鍐嶆妫€鏌ョ己澶卞€?
print(df[cat_cols].isnull().sum())

#绗洓闃舵锛氱被鍒壒寰佺紪鐮?
#鏈€绠€鍗曠殑锛歭ebelencoder鎶婄被鍒瓧绗︿覆杞垚鏁板瓧缂栧彿锛岃繖涓€姝ョ殑鐩殑鍙槸璁﹍ogisiticregression,labelencoding瀵筶ogisticregression涓嶆槸鏈€浼樺仛娉?
from sklearn.preprocessing import LabelEncoder

for col in cat_cols:
       le = LabelEncoder()
       df[col] = le.fit_transform(df[col].astype(str))
print(df[cat_cols].head())

#缂栫爜瀹屾垚鍚庯紝灏卞彲浠ユ瀯閫犵壒寰佸拰鏍囩

x = df[cat_cols]
y = df[target]

#鐒跺悗杩涘叆鍒掑垎璁粌闆嗗拰娴嬭瘯闆嗭紝璁粌logistic regression锛岃绠梐uc鍜宭ogloss
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss

#绗簲闃舵锛氭瀯閫犵壒寰佸拰鏍囩
x = df[cat_cols]
y = df[target]

#绗叚闃舵锛氬垝鍒嗚缁冮泦鍜屾祴璇曢泦
X_train,X_test,Y_train,Y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
#绗竷闃舵锛氳缁僱ogistic regression
model = LogisticRegression(
       max_iter=1000,
       solver="lbfgs",
       n_jobs=1
)
model.fit(X_train,Y_train)
#绗叓闃舵锛氶娴嬬偣鍑绘鐜?
y_pred = model.predict_proba(X_test)[:,1]
#绗節闃舵锛氳瘎浼版ā鍨?
auc = roc_auc_score(Y_test,y_pred)
loss = log_loss(Y_test,y_pred)

print("AUC:",auc)
print("LogLoss:",loss)
