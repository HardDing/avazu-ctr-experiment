#1.导入
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score,log_loss
from fm_new_model import FM
from fm_dataset import prepare_fm_data
#2.实验配置
DATA_PATH = r"kaggle点击率预测-预测移动广告是否会被点击\train.gz"
NROWS_LIST = [100_000,500_000,1_000_000]
BATCH_SIZE = 1024
EMBEDDING_DIM = 32
LEARNING_RATE = 1E-3
EPOCHS = 10
PATIENCE = 2
SEED = 42

#3.固定随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

#只划一次validation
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
#main experiment
def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(
        "Device:",
        device
    )
    data_size_results = []

    for nrows in NROWS_LIST:
        print(
            "\n"
            + "=" * 70
        )
        print(
            f"Start Data Size Experiment: "
            f"NROWS = {nrows:,}"
        )
        print(
            "=" * 70
        )
        #固定随机种子
        set_seed(SEED)
        #根据当前数据规模重新准备数据
        (
            train_loader,
            val_loader,
            num_features
        ) = prepare_fm_data(
            data_path = DATA_PATH,
            nrows = nrows,
            batch_size = BATCH_SIZE
        )

        print(
            "Number of features:",
            num_features
        )

        #每个数据规模重新创建一个全新的FM
        set_seed(SEED)
        model = FM(
            num_features = num_features,
            embedding_dim = EMBEDDING_DIM
        ).to(device)

        #loss
        criterion = (
            nn.BCEWithLogitsLoss()
        )
        #optimizer
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr = LEARNING_RATE
        )

        #Early Stoppping Variables
        best_auc = 0.0
        best_epoch = 0
        best_logloss = None
        best_val_loss = None
        patience_counter = 0

        #epoch loop
        for epoch in range(EPOCHS):
            #trainning
            train_loss = train_one_epoch(
                model = model,
                train_loader = train_loader,
                criterion = criterion,
                optimizer = optimizer,
                device = device
            )
            #validation
            (
                val_loss,
                val_auc,
                val_logloss
            ) = evaluate(
                model = model,
                val_loader = val_loader,
                criterion = criterion,
                device = device
            )
            #log
            print(

                f"Data Size:{nrows:,} | "

                f"Epoch {epoch + 1}/{EPOCHS} | "

                f"Train Loss:{train_loss:.4f} | "

                f"Val Loss:{val_loss:.4f} | "

                f"Val AUC:{val_auc:.4f} | "

                f"Val LogLoss:{val_logloss:.4f}"
            )
            #best model
            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = (
                    epoch + 1
                )
                best_logloss = (
                    val_logloss
                )
                best_val_loss = (
                    val_loss
                )
                #AUC提升后patience清零
                patience_counter = 0
                #保存当前最佳模型
                torch.save(
                    {
                        "model_state_dict":
                            model.state_dict(),

                        "num_features":
                            num_features,

                        "embedding_dim":
                            EMBEDDING_DIM,

                        "nrows":
                            nrows,

                        "batch_size":
                            BATCH_SIZE,

                        "learning_rate":
                            LEARNING_RATE,

                        "best_auc":
                            best_auc,

                        "best_epoch":
                            best_epoch,

                        "best_logloss":
                            best_logloss,

                        "seed":
                            SEED
                    },
                    f"best_fm_scale_{nrows}.pt"
                )
                #No Improvement
            else:
                patience_counter += 1
                print(
                    f"No Improvement."
                    f"Early stopping counter: "
                    f"{patience_counter}/"
                    f"{PATIENCE}"
                )
                #Early Stopping
            if (
                    patience_counter
                    >= PATIENCE
                ):

                    print(

                        f"Early stopping "
                        f"triggered at "
                        f"epoch {epoch + 1}"
                    )

                    break
        #当前数据规模训练结束
        data_size_results.append(
            {
                "data_size":
                    nrows,

                "num_features":
                    num_features,

                "embedding_dim":
                    EMBEDDING_DIM,

                "best_epoch":
                    best_epoch,

                "best_auc":
                    best_auc,

                "best_logloss":
                    best_logloss,

                "best_val_loss":
                    best_val_loss
            }
        )

        print(
            "\n"
            + "-" * 70
        )


        print(
            f"Data Size = "
            f"{nrows:,} Finished"
        )


        print(
            f"Number of Features: "
            f"{num_features}"
        )


        print(
            f"Best Epoch: "
            f"{best_epoch}"
        )


        print(
            f"Best Validation AUC: "
            f"{best_auc:.4f}"
        )


        print(
            f"Best Validation LogLoss: "
            f"{best_logloss:.4f}"
        )


        print(
            "-" * 70
        )
        #Final Summary
        print(
                "\n"
                + "=" * 80
            )


        print(
            "FM Data Size Sensitivity "
            "Experiment Results"
        )


        print(
        "=" * 80
        )


    for result in data_size_results:

        print(

            f"Data Size:"
            f"{result['data_size']:>10,} | "

            f"Features:"
            f"{result['num_features']:>7} | "

            f"Best Epoch:"
            f"{result['best_epoch']:>2} | "

            f"AUC:"
            f"{result['best_auc']:.4f} | "

            f"LogLoss:"
            f"{result['best_logloss']:.4f}"
        )

    #Save Experiment Results
    results_df = pd.DataFrame(
        data_size_results
    )


    results_df.to_csv(

        "fm_data_size_results.csv",

        index=False
    )


    print(
        "\nExperiment results saved to: "
        "fm_data_size_results.csv"
    )

#Run
if __name__ == "__main__":
    main()
