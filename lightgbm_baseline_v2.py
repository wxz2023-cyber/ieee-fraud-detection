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
# 1. 读取训练集和验证集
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
val.pop("TransactionID")

X_train = train
X_val = val

assert X_train.columns.equals(X_val.columns)

print("原始训练集维度：", X_train.shape)
print("原始验证集维度：", X_val.shape)

# ==================================================
# 2. 计算训练集各特征的缺失率
# ==================================================

missing_rate = X_train.isna().mean()

missing_rate = missing_rate.sort_values(
    ascending=False
)

print("=" * 60)
print("缺失率最高的20个特征")
print("=" * 60)

print(missing_rate.head(20))

missing_rate.to_csv(
    BASE_DIR / "v2_missing_rate.csv",
    header=["missing_rate"]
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

# ==================================================
# 5. 设置四种实验方案
# ==================================================

experiments = {
    "V2_A": 0.95,
    "V2_B": 0.90,
    "V2_C": 0.80,
    "V2_D": 0.50
}

results = []

# ==================================================
# 6. 定义模型训练函数
# ==================================================

def run_experiment(name, missing_threshold):

    print("=" * 60)
    print("当前实验：", name)
    print("缺失率阈值：", missing_threshold)
    print("=" * 60)

    # --------------------------------------------------
    # 6.1 筛选需要删除的特征
    # --------------------------------------------------

    drop_cols = missing_rate[
        missing_rate > missing_threshold
    ].index.tolist()

    keep_cols = [
        col for col in X_train.columns
        if col not in drop_cols
    ]

    X_train_new = X_train[keep_cols]
    X_val_new = X_val[keep_cols]

    current_categorical_cols = [
        col for col in categorical_cols
        if col in keep_cols
    ]

    print("原始特征数量：", X_train.shape[1])
    print("删除特征数量：", len(drop_cols))
    print("剩余特征数量：", len(keep_cols))

    # 保存删除的字段
    pd.DataFrame({
        "feature": drop_cols,
        "missing_rate": missing_rate.loc[
            drop_cols
        ].values
    }).to_csv(
        BASE_DIR / f"lightgbm_{name}_dropped.csv",
        index=False
    )

    # --------------------------------------------------
    # 6.2 创建模型
    # 与 V1 保持相同参数
    # --------------------------------------------------

    model = lgb.LGBMClassifier(
        objective="binary",
        metric="average_precision",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        max_bin=127,
        class_weight=None,
        device_type="cpu",
        n_jobs=10,
        force_col_wise=True,
        random_state=42,
        verbosity=-1
    )

    # --------------------------------------------------
    # 6.3 训练模型
    # --------------------------------------------------

    start_time = time.time()

    model.fit(
        X_train_new,
        y_train,

        eval_set=[
            (X_val_new, y_val)
        ],

        categorical_feature=current_categorical_cols,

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
    # 6.4 验证集预测
    # --------------------------------------------------

    y_prob = model.predict_proba(
        X_val_new,
        num_iteration=model.best_iteration_
    )[:, 1]

    threshold = 0.5

    y_pred = (
        y_prob >= threshold
    ).astype("int8")

    # --------------------------------------------------
    # 6.5 计算评价指标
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

    # --------------------------------------------------
    # 6.6 输出实验结果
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

    print("最佳迭代次数：", model.best_iteration_)
    print(f"训练耗时：{train_seconds:.2f} 秒")

    # --------------------------------------------------
    # 6.7 保存模型
    # --------------------------------------------------

    model.booster_.save_model(
        str(
            BASE_DIR /
            f"lightgbm_{name}_model.txt"
        ),
        num_iteration=model.best_iteration_
    )

    # --------------------------------------------------
    # 6.8 保存特征重要性
    # --------------------------------------------------

    importance = pd.DataFrame({
        "feature": keep_cols,

        "importance": model.booster_.feature_importance(
            importance_type="gain"
        )
    })

    importance.sort_values(
        "importance",
        ascending=False
    ).to_csv(
        BASE_DIR /
        f"lightgbm_{name}_importance.csv",
        index=False
    )

    # --------------------------------------------------
    # 6.9 记录实验指标
    # --------------------------------------------------

    return {
        "model": name,
        "missing_threshold": missing_threshold,
        "dropped_features": len(drop_cols),
        "feature_count": len(keep_cols),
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
    }


# ==================================================
# 7. 依次运行四种实验
# ==================================================

for name, threshold in experiments.items():

    result = run_experiment(
        name,
        threshold
    )

    results.append(result)

v2_results = pd.DataFrame(results)

# ==================================================
# 8. 读取 V1 实验结果
# ==================================================

baseline = pd.read_csv(
    BASE_DIR / "lightgbm_v1_metrics.csv"
)

baseline["missing_threshold"] = 1.0
baseline["dropped_features"] = 0

# 合并 V1 和 V2 的结果

comparison = pd.concat(
    [baseline, v2_results],
    ignore_index=True
)

# ==================================================
# 9. 计算相对于 V1 的指标变化
# ==================================================

baseline_ap = baseline["ap"].iloc[0]
baseline_f1 = baseline["f1"].iloc[0]
baseline_recall = baseline["recall"].iloc[0]

comparison["ap_change"] = (
    comparison["ap"] - baseline_ap
)

comparison["f1_change"] = (
    comparison["f1"] - baseline_f1
)

comparison["recall_change"] = (
    comparison["recall"] - baseline_recall
)

# ==================================================
# 10. 输出最终对比结果
# ==================================================

show_cols = [
    "model",
    "dropped_features",
    "feature_count",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "ap",
    "pr_auc",
    "ap_change",
    "train_seconds"
]

print("=" * 80)
print("LightGBM V1 与 V2 实验对比")
print("=" * 80)

print(
    comparison[show_cols]
    .round(6)
    .to_string(index=False)
)

# ==================================================
# 11. 确定 AP 最高的方案
# ==================================================

best = comparison.loc[
    comparison["ap"].idxmax()
]

print("=" * 60)
print("当前最优方案")
print("=" * 60)

print("模型名称：", best["model"])
print("保留特征数量：", best["feature_count"])
print("删除特征数量：", best["dropped_features"])
print("AP：", best["ap"])
print("F1：", best["f1"])
print("Recall：", best["recall"])
print("相对于 V1 的 AP 变化：", best["ap_change"])

# ==================================================
# 12. 保存全部对比结果
# ==================================================

comparison.to_csv(
    BASE_DIR / "lightgbm_v2_comparison.csv",
    index=False
)

print("=" * 60)
print("全部实验完成")
print("对比结果已保存")
print("原始数据未被修改")
print("测试集未参与实验")
print("=" * 60)