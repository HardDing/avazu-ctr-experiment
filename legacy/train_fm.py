import torch
import random
import numpy as np
import torch.nn as nn
from fm_new_model import FM
from fm_dataset import prepare_fm_data
from sklearn.metrics  import roc_auc_score,log_loss

#开始定义训练配置
DATA_PATH = r"kaggle点击率预测-预测移动广告是否会被点击\kaggle点击率预测.zip"
# NROWS = 100000
NROWS_LIST = [100_000，500_000，1_000_000]
BATCH_SIZE = 1024
EMBEDDING_DIMS = 32
LEARNING_RATE = 1e-3
EPOCHS = 10
PATIENCE = 2
SEED = 42
MIN_DELTA = 1e-4



#新增一个函数，train_one_epoch，把train_loader里的数据全部训练一遍,训练模型、更新参数
#先写函数壳子
def train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
):
    #告诉pytorch我现在要训练模型了
    model.train()
    #准备统计整个epoch的loss
    total_loss = 0.0
    total_samples = 0.0
    #开始遍历DataLoader
    for batch_x,batch_y in train_loader:
        #接下来把8万训练样本全部 走一遍
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        #把数据送到cpu/gpu
        #然后清空上一次的梯度
        optimizer.zero_grad()
        #模型真正接收Avazu数据的位置
        logits = model(batch_x)
        #计算Loss
        loss = criterion (
            logits,
            batch_y
        )
        #继续反向传播
        loss.backward()
        #更新FM参数
        optimizer.step()
        #统计这batch的样本数
        batch_size = batch_x.size(0)
        #累加loss
        total_loss += loss.item() * batch_size
        #累计样本数
        total_samples += batch_size
    #循环结束后求平均loss
    average_loss = total_loss / total_samples
    return average_loss


#evaluate(),不更新参数，只评估evaluation表现
def evaluate(
        model,
        val_loader,
        criterion,
        device
):
    model.eval()
    #准备统计Loss和预测结果
    total_loss = 0.0
    total_samples = 0
    all_labels = []
    #用于保存所有真实标签
    all_probs = []
    #用于保存模型预测点击概率
    #为什么要把整个validation收集起来？因为roc需要整体真实标签+预测概率
    #接下来，关闭梯度
    with torch.no_grad():
        for batch_x ,batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            #算validation loss
            loss = criterion(
                logits,
                batch_y
            )
            #转换成概率
            probs = torch.sigmoid(logits)
            #统计validation loss
            batch_size = batch_x.size(0)
            total_loss += (
                loss.item() * batch_size
            )
            total_samples += batch_size
            #收集标签
            all_labels.extend(batch_y.cpu().numpy())
            #收集预测概率
            all_probs.extend(
                probs.cpu().numpy()
            )
    #算平均validation loss
    average_loss = (
        total_loss
        / total_samples
    )
    #计算AUC
    auc = roc_auc_score(
        all_labels,
        all_probs
    )
    #计算LogLoss
    val_logloss = log_loss(
        all_labels,
        all_probs
    )
    return (average_loss,auc,val_logloss)


#定义device
device = torch.device("cuda"
                      if torch.cuda.is_available()
                      else "cpu")
print("Device:",device)

#调用prepare_fm_data()
train_loader,val_loader,num_features = (
    prepare_fm_data(
        data_path= DATA_PATH,
        nrows=NROWS,
        batch_size=BATCH_SIZE
    )
)
print("Number of features:",num_features)
# 单组实验
# #保留一个正式的日志
# print("Number of features:",
#       num_features)
# #创建FM
# model = FM(
#     num_features = num_features,
#     embedding_dim = EMBEDDING_DIM
# ).to(device)

# #定义Loss
# criterion = nn.BCEWithLogitsLoss()

# #定义Optimizer
# optimizer = torch.optim.Adam(
#     model.parameters(),
#     lr = LEARNING_RATE
# )

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


#多组实验
#先创建一个保存三组结果的列表
experiments_results = []
#开始套Embedding Dimension循环
for embedding_dim in EMBEDDING_DIMS:
    set_seed(SEED)
    print("\n" + "=" * 60)
    print(f"Start Experiment:Embedding Dim = {embedding_dim}")
    print("=" * 60)
    #开始每组实验重新创建FM
    model = FM(
        num_features=num_features,
        embedding_dim=embedding_dim
    ).to(device)
    #每组实验必须重新创建Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = LEARNING_RATE
    )
    criterion = nn.BCEWithLogitsLoss()
    #每组实验重新初始化best指标
    best_auc = 0.0
    best_epoch = 0
    best_logloss = None
    patience_counter = 0

    #epoch loop
    for epoch in range(EPOCHS):
        #训练一个epoch

        train_loss = train_one_epoch(
            model = model,
            train_loader=train_loader,
            criterion = criterion,
            optimizer = optimizer,
            device = device
        )


        val_loss,val_auc,val_logloss = evaluate(
            model = model,
            val_loader=val_loader,
            criterion=criterion,
            device = device
        )

        print(
            f"Embedding Dim:{embedding_dim}|"
            f"Epoch {epoch + 1} / {EPOCHS}|"
            f"Train Loss:{train_loss:.4f}|"
            f"Val Loss:{val_loss:.4f}|"
            f"Val AUC:{val_auc:.4f}|"
            f"Val LogLoss:{val_logloss:.4f}")

        #保存当前最好的模型
        if val_auc > best_auc + MIN_DELTA:
            best_auc = val_auc
            best_epoch = epoch + 1
            best_logloss = val_logloss

            #AUC提高了，重新计数
            patience_counter = 0
            #告诉模型还在进步，再给它训练的机会
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_features": num_features,
                    "embedding_dim": embedding_dim,
                    "best_auc": best_auc,
                    "best_epoch": best_epoch,
                    "best_logloss": best_logloss
                },
                f"best_fm_dim_{embedding_dim}.pt"
            )
        else:
            patience_counter += 1
            print(f"No Improvement."
                  f"Early stopping counter:"
                  f"{patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print(f"Early stopping triggered"
                      f"at epoch{epoch+1}"
                      )
                break

        #一组训练完，把结果保存到列表
    experiments_results.append(
        {
            "embedding_dim":embedding_dim,
            "best_epoch":best_epoch,
            "best_auc":best_auc,
            "best_logloss":best_logloss
        }
    )
    print(
        f"\nEmbedding Dim = {embedding_dim} Finished"
    )

    print(
        f"Best Epoch: {best_epoch}"
    )

    print(
        f"Best Validation AUC: {best_auc:.4f}"
    )

    print(
        f"Best Validation LogLoss: {best_logloss:.4f}"
    )
#三个实验全部跑完以后统一输出
print("\n" + "=" * 60 )
print("Embedding Dimension Experiment Results")
print("="*60)

for result in experiments_results:
    print(
        f"Dim:{result['embedding_dim']:2d}|"
        f"Best Epoch:{result['best_epoch']}|"
        f"AUC:{result['best_auc']:.4f}|"
        f"LogLoss:{result['best_logloss']:.4f}"
    )
