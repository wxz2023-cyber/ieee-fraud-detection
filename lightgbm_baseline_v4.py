import time
from pathlib import Path

import pandas as pd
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

# ==================================================
# 1. 读取数据
# ==================================================

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet"
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet"
)

y_train = train.pop("isFraud").astype("int8")
y_val = val.pop("isFraud").astype("int8")

train.pop("TransactionID")

val_ids = val.pop("TransactionID")

X_train = train
X_val = val

assert X_train.columns.equals(X_val.columns)
assert X_train.shape[1] == 432

print("训练集维度：", X_train.shape)
print("验证集维度：", X_val.shape)

# ==================================================
# 2. 计算样本不平衡程度
# ==================================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

imbalance_ratio = (
    negative_count / positive_count
)

print("=" * 60)
print("训练集样本不平衡情况")
print("=" * 60)

print("正常交易数量：", negative_count)
print("欺诈交易数量：", positive_count)

print(
    f"负正样本比例：{imbalance_ratio:.6f}:1"
)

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

# ==================================================
# 4. 统一类别编码
# ==================================================

for col in categorical_cols:

    X_train[col] = X_train[col].astype(
        "category"
    )

    categories = X_train[col].cat.categories

    X_val[col] = pd.Categorical(
        X_val[col],
        categories=categories
    )

print("类别特征处理完成")

# ==================================================
# 5. 定义四种实验方案
# ==================================================

experiments = {
    "V4_A": 2.0,
    "V4_B": 5.0,
    "V4_C": 10.0,
    "V4_D": float(imbalance_ratio)
}

results = []

# ==================================================
# 6. 定义模型训练函数
# ==================================================

def run_experiment(name, positive_weight):

    print("=" * 60)
    print("当前实验：", name)
    print("正样本权重：", positive_weight)
    print("=" * 60)

    # --------------------------------------------------
    # 6.1 创建模型
    # --------------------------------------------------

    model = lgb.LGBMClassifier(

        objective="binary",
        metric="average_precision",

        n_estimators=500,
        learning_rate=0.05,

        num_leaves=31,
        min_child_samples=20,
        max_bin=127,

        # 本次实验唯一主动调整的参数
        scale_pos_weight=positive_weight,

        class_weight=None,

        device_type="cpu",
        n_jobs=10,

        force_col_wise=True,

        random_state=42,
        verbosity=-1
    )

    # --------------------------------------------------
    # 6.2 训练模型
    # --------------------------------------------------

    start_time = time.time()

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

            lgb.log_evaluation(50)
        ]
    )

    train_seconds = time.time() - start_time

    # --------------------------------------------------
    # 6.3 验证集预测
    # --------------------------------------------------

    y_prob = model.predict_proba(
        X_val,
        num_iteration=model.best_iteration_
    )[:, 1]

    threshold = 0.5

    y_pred = (
        y_prob >= threshold
    ).astype("int8")

    # --------------------------------------------------
    # 6.4 计算评价指标
    # --------------------------------------------------

    accuracy = accuracy_score(y_val, y_pred)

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

    ap = average_precision_score(
        y_val,
        y_prob
    )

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

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # 正常交易误报率
    fpr = fp / (fp + tn)

    # --------------------------------------------------
    # 6.5 输出实验结果
    # --------------------------------------------------

    print("=" * 60)
    print(name, "实验结果")
    print("=" * 60)

    print(f"Accuracy：  {accuracy:.6f}")
    print(f"Precision： {precision:.6f}")
    print(f"Recall：    {recall:.6f}")
    print(f"F1-score：  {f1:.6f}")
    print(f"ROC-AUC：   {roc_auc:.6f}")
    print(f"AP：        {ap:.6f}")
    print(f"PR-AUC：    {pr_auc:.6f}")
    print(f"FPR：       {fpr:.6f}")

    print("\n混淆矩阵：")

    print("TN：", tn)
    print("FP：", fp)
    print("FN：", fn)
    print("TP：", tp)

    print("最佳迭代次数：", model.best_iteration_)
    print(f"训练耗时：{train_seconds:.2f} 秒")

    # --------------------------------------------------
    # 6.6 保存模型
    # --------------------------------------------------

    model.booster_.save_model(
        str(BASE_DIR / f"lightgbm_{name}_model.txt"),
        num_iteration=model.best_iteration_
    )

    # --------------------------------------------------
    # 6.7 保存验证集预测结果
    # 为下一阶段阈值优化做准备
    # --------------------------------------------------

    predictions = pd.DataFrame({

        "TransactionID": val_ids,

        "isFraud": y_val,

        "fraud_score": y_prob,

        "prediction": y_pred
    })

    predictions.to_csv(
        BASE_DIR / f"lightgbm_{name}_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # 6.8 保存特征重要性
    # --------------------------------------------------

    importance = pd.DataFrame({

        "feature": X_train.columns,

        "importance": model.booster_.feature_importance(
            importance_type="gain"
        )
    })

    importance.sort_values(
        "importance",
        ascending=False
    ).to_csv(
        BASE_DIR / f"lightgbm_{name}_importance.csv",
        index=False
    )

    # --------------------------------------------------
    # 6.9 保存训练过程
    # --------------------------------------------------

    history = pd.DataFrame(
        model.evals_result_["valid_0"]
    )

    history.index = history.index + 1

    history.to_csv(
        BASE_DIR / f"lightgbm_{name}_history.csv",
        index_label="iteration"
    )

    # --------------------------------------------------
    # 6.10 返回实验结果
    # --------------------------------------------------

    return {
        "model": name,

        "train_samples": len(X_train),
        "val_samples": len(X_val),

        "positive_weight": positive_weight,
        "feature_count": X_train.shape[1],
        "threshold": threshold,

        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,

        "roc_auc": roc_auc,
        "ap": ap,
        "pr_auc": pr_auc,
        "fpr": fpr,

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,

        "best_iteration": model.best_iteration_,
        "train_seconds": train_seconds
    }


# ==================================================
# 7. 依次运行四种实验
# ==================================================

for name, weight in experiments.items():

    result = run_experiment(name, weight)

    results.append(result)

v4_results = pd.DataFrame(results)

# ==================================================
# 8. 读取 V1 Baseline
# ==================================================

baseline = pd.read_csv(
    BASE_DIR / "lightgbm_v1_metrics.csv"
)

baseline["positive_weight"] = 1.0

baseline["fpr"] = (
    baseline["fp"]
    / (baseline["fp"] + baseline["tn"])
)

# ==================================================
# 9. 合并实验结果
# ==================================================

comparison = pd.concat(
    [baseline, v4_results],
    ignore_index=True
)

comparison["ap_change"] = (
    comparison["ap"]
    - baseline["ap"].iloc[0]
)

comparison["recall_change"] = (
    comparison["recall"]
    - baseline["recall"].iloc[0]
)

comparison["f1_change"] = (
    comparison["f1"]
    - baseline["f1"].iloc[0]
)

# ==================================================
# 10. 输出模型对比
# ==================================================

show_cols = [

    "model",
    "positive_weight",

    "precision",
    "recall",
    "f1",

    "roc_auc",
    "ap",
    "pr_auc",
    "fpr",

    "ap_change",
    "recall_change",
    "train_seconds"
]

print("=" * 100)
print("LightGBM V1 与 V4 实验对比")
print("=" * 100)

print(
    comparison[show_cols]
    .round(6)
    .to_string(index=False)
)

# ==================================================
# 11. 输出混淆矩阵对比
# ==================================================

print("=" * 60)
print("各模型混淆矩阵对比")
print("=" * 60)

print(
    comparison[
        ["model", "positive_weight", "tn", "fp", "fn", "tp"]
    ].to_string(index=False)
)

# ==================================================
# 12. 分别寻找最优模型
# ==================================================

for metric in ["ap", "f1", "recall"]:

    best = comparison.loc[
        comparison[metric].idxmax()
    ]

    print("=" * 60)

    print(f"{metric.upper()} 最高的模型：")

    print("模型名称：", best["model"])
    print("正样本权重：", best["positive_weight"])

    print("Precision：", best["precision"])
    print("Recall：", best["recall"])
    print("F1：", best["f1"])
    print("AP：", best["ap"])
    print("FPR：", best["fpr"])

# ==================================================
# 13. 保存实验结果
# ==================================================

comparison.to_csv(
    BASE_DIR / "lightgbm_v4_comparison.csv",
    index=False
)

print("=" * 60)
print("V4 全部实验完成")
print("实验结果已保存")
print("原始数据未被修改")
print("测试集未参与实验")
print("=" * 60)