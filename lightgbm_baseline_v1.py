import time
from pathlib import Path

import pandas as pd
import numpy as np
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

start_time = time.time()

# ==================================================
# 1. 读取数据
# ==================================================

print("=" * 60)
print("一、读取数据")
print("=" * 60)

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet"
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet"
)

print("训练集维度：", train.shape)
print("验证集维度：", val.shape)

# ==================================================
# 2. 分离输入特征与标签
# ==================================================

y_train = train.pop("isFraud").astype("int8")
y_val = val.pop("isFraud").astype("int8")

# 交易编号不作为输入特征
train.pop("TransactionID")
val.pop("TransactionID")

X_train = train
X_val = val

assert X_train.columns.equals(X_val.columns)
assert X_train.shape[1] == 432

print("=" * 60)
print("二、特征与标签")
print("=" * 60)

print("X_train：", X_train.shape)
print("y_train：", y_train.shape)

print("X_val：", X_val.shape)
print("y_val：", y_val.shape)

print("\n训练集标签分布：")
print(y_train.value_counts())

# ==================================================
# 3. 识别类别特征
# ==================================================

categorical_cols = [
    col for col in X_train.columns
    if pd.api.types.is_string_dtype(
        X_train[col].dtype
    )
    or isinstance(
        X_train[col].dtype,
        pd.CategoricalDtype
    )
]

# 使用数字表示的类别特征
numeric_categorical_cols = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2"
]

for col in numeric_categorical_cols:

    if col in X_train.columns:

        if col not in categorical_cols:

            categorical_cols.append(col)

print("=" * 60)
print("三、类别特征处理")
print("=" * 60)

print("类别特征数量：", len(categorical_cols))
print("类别特征名称：", categorical_cols)

# ==================================================
# 4. 统一类别编码
# ==================================================

for col in categorical_cols:

    # 训练集转换为类别类型
    X_train[col] = X_train[col].astype(
        "category"
    )

    # 获取训练集类别集合
    categories = X_train[col].cat.categories

    # 验证集使用相同的类别集合
    X_val[col] = pd.Categorical(
        X_val[col],
        categories=categories
    )

print("类别特征处理完成")

# ==================================================
# 5. 创建 LightGBM 模型
# ==================================================

print("=" * 60)
print("四、创建 LightGBM 模型")
print("=" * 60)

model = lgb.LGBMClassifier(

    objective="binary",

    # 使用AP作为训练评价指标
    metric="average_precision",

    # 最大迭代次数
    n_estimators=500,

    # 学习率
    learning_rate=0.05,

    # 每棵树最大叶子数量
    num_leaves=31,

    # 每个叶子的最小样本数量
    min_child_samples=20,

    # 特征直方图最大分箱数量
    max_bin=127,

    # 暂不处理样本不平衡
    class_weight=None,

    # 使用服务器CPU
    device_type="cpu",

    # 使用10个CPU线程
    n_jobs=10,

    force_col_wise=True,

    random_state=42,

    verbosity=-1
)

# ==================================================
# 6. 模型训练
# ==================================================

print("=" * 60)
print("五、开始训练 LightGBM")
print("=" * 60)

train_start = time.time()

model.fit(

    X_train,
    y_train,

    eval_set=[
        (X_val, y_val)
    ],

    categorical_feature=categorical_cols,

    callbacks=[

        lgb.early_stopping(
            stopping_rounds=40,
            first_metric_only=True
        ),

        lgb.log_evaluation(
            period=20
        )
    ]
)

train_seconds = time.time() - train_start

print("最佳迭代次数：", model.best_iteration_)

print(
    f"模型训练耗时：{train_seconds:.2f} 秒"
)

# ==================================================
# 7. 验证集预测
# ==================================================

print("=" * 60)
print("六、验证集预测")
print("=" * 60)

# 获取属于欺诈类别的预测概率
y_prob = model.predict_proba(
    X_val,
    num_iteration=model.best_iteration_
)[:, 1]

# 固定分类阈值
threshold = 0.5

y_pred = (
    y_prob >= threshold
).astype("int8")

print("分类阈值：", threshold)

print(
    "预测为欺诈的交易数量：",
    y_pred.sum()
)

# ==================================================
# 8. 计算评价指标
# ==================================================

accuracy = accuracy_score(
    y_val,
    y_pred
)

precision = precision_score(
    y_val,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_val,
    y_prob
)

# Average Precision
ap = average_precision_score(
    y_val,
    y_prob
)

# PR-AUC
pr_precision, pr_recall, _ = (
    precision_recall_curve(
        y_val,
        y_prob
    )
)

pr_auc = auc(
    pr_recall,
    pr_precision
)

print("=" * 60)
print("七、LightGBM Baseline V1 实验结果")
print("=" * 60)

print(f"Accuracy：  {accuracy:.6f}")
print(f"Precision： {precision:.6f}")
print(f"Recall：    {recall:.6f}")
print(f"F1-score：  {f1:.6f}")
print(f"ROC-AUC：   {roc_auc:.6f}")
print(f"AP：        {ap:.6f}")
print(f"PR-AUC：    {pr_auc:.6f}")

print(
    f"验证集真实欺诈率：{y_val.mean():.4%}"
)

# ==================================================
# 9. 混淆矩阵
# ==================================================

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("=" * 60)
print("八、混淆矩阵")
print("=" * 60)

print(cm)

print("TN 正确识别的正常交易：", tn)
print("FP 被误判为欺诈的正常交易：", fp)
print("FN 未被识别的欺诈交易：", fn)
print("TP 正确识别的欺诈交易：", tp)

# ==================================================
# 10. 特征重要性
# ==================================================

importance = pd.DataFrame({

    "feature": X_train.columns,

    "importance": model.booster_.feature_importance(
        importance_type="gain"
    )
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("=" * 60)
print("九、特征重要性 Top 20")
print("=" * 60)

print(
    importance.head(20).to_string(index=False)
)

# ==================================================
# 11. 保存实验指标
# ==================================================

metrics = pd.DataFrame([{

    "model": "LightGBM_Baseline_V1",

    "train_samples": len(X_train),
    "val_samples": len(X_val),

    "feature_count": X_train.shape[1],

    "threshold": threshold,

    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,

    "roc_auc": roc_auc,
    "ap": ap,
    "pr_auc": pr_auc,

    "tn": tn,
    "fp": fp,
    "fn": fn,
    "tp": tp,

    "best_iteration": model.best_iteration_,

    "train_seconds": train_seconds

}])

metrics.to_csv(
    BASE_DIR / "lightgbm_v1_metrics.csv",
    index=False
)

# ==================================================
# 12. 保存特征重要性
# ==================================================

importance.to_csv(
    BASE_DIR / "lightgbm_v1_importance.csv",
    index=False
)

# ==================================================
# 13. 保存模型
# ==================================================

model.booster_.save_model(
    str(BASE_DIR / "lightgbm_v1_model.txt"),
    num_iteration=model.best_iteration_
)

# ==================================================
# 14. 保存训练过程
# ==================================================

history = pd.DataFrame(
    model.evals_result_["valid_0"]
)

history.index = history.index + 1

history.to_csv(
    BASE_DIR / "lightgbm_v1_history.csv",
    index_label="iteration"
)

print("=" * 60)
print("十、实验完成")
print("=" * 60)

print("评价指标已保存")
print("特征重要性已保存")
print("模型已保存")
print("训练过程已保存")

print(
    f"总运行耗时：{time.time() - start_time:.2f} 秒"
)

print("测试集未参与本次实验")