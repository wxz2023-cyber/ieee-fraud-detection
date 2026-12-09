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
val.pop("TransactionID")

X_train = train
X_val = val

assert X_train.columns.equals(X_val.columns)
assert X_train.shape[1] == 432

original_cols = X_train.columns.tolist()

print("原始训练集维度：", X_train.shape)
print("原始验证集维度：", X_val.shape)

# ==================================================
# 2. 定义不同类型的特征
# ==================================================

feature_groups = {
    "V": [
        c for c in original_cols
        if c.startswith("V") and c[1:].isdigit()
    ],

    "C": [
        c for c in original_cols
        if c.startswith("C") and c[1:].isdigit()
    ],

    "D": [
        c for c in original_cols
        if c.startswith("D") and c[1:].isdigit()
    ],

    "M": [
        c for c in original_cols
        if c.startswith("M") and c[1:].isdigit()
    ],

    "id": [
        c for c in original_cols
        if c.startswith("id_")
    ],

    "card": [
        c for c in original_cols
        if c.startswith("card")
    ],

    "addr": [
        c for c in original_cols
        if c.startswith("addr")
    ],

    "email": [
        c for c in original_cols
        if c in ["P_emaildomain", "R_emaildomain"]
    ],

    "device": [
        c for c in original_cols
        if c in ["DeviceType", "DeviceInfo"]
    ]
}

print("=" * 60)
print("原始特征分组")
print("=" * 60)

for name, cols in feature_groups.items():
    print(name, "特征数量：", len(cols))

# ==================================================
# 3. 定义缺失值特征工程函数
# ==================================================

def build_missing_features(data):

    new_features = pd.DataFrame(
        index=data.index
    )

    # 全局缺失数量
    new_features["missing_count"] = (
        data[original_cols]
        .isna()
        .sum(axis=1)
        .astype("int16")
    )

    # 分组缺失数量
    for name, cols in feature_groups.items():

        if len(cols) == 0:
            continue

        feature_name = f"{name}_missing_count"

        new_features[feature_name] = (
            data[cols]
            .isna()
            .sum(axis=1)
            .astype("int16")
        )

    return new_features


# ==================================================
# 4. 生成缺失值特征
# ==================================================

# 在类别转换之前计算真实缺失情况
train_missing = build_missing_features(X_train)
val_missing = build_missing_features(X_val)

print("=" * 60)
print("新增缺失值特征")
print("=" * 60)

print(train_missing.head().to_string())

print("\n新增特征数量：", train_missing.shape[1])
print("\n新增特征统计：")

print(
    train_missing.describe()
    .round(4)
    .to_string()
)

# ==================================================
# 5. 分析缺失数量与欺诈率之间的关系
# ==================================================

analysis = pd.DataFrame({
    "missing_count": train_missing["missing_count"],
    "isFraud": y_train
})

analysis["missing_group"] = pd.cut(
    analysis["missing_count"],
    bins=[-1, 50, 100, 150, 200, 250, 300, 350, 432]
)

missing_report = analysis.groupby(
    "missing_group",
    observed=False
).agg(
    total_count=("isFraud", "size"),
    fraud_count=("isFraud", "sum"),
    fraud_rate=("isFraud", "mean")
)

missing_report["risk_lift"] = (
    missing_report["fraud_rate"]
    / y_train.mean()
)

print("=" * 60)
print("不同缺失数量区间的欺诈情况")
print("=" * 60)

print(
    missing_report.round(4).to_string()
)

missing_report.to_csv(
    BASE_DIR / "v3_missing_count_analysis.csv"
)

# ==================================================
# 6. 类别特征识别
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
# 7. 统一类别编码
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
# 8. 定义两种实验方案
# ==================================================

experiments = {
    "V3_A": ["missing_count"],

    "V3_B": train_missing.columns.tolist()
}

results = []

# ==================================================
# 9. 定义模型训练函数
# ==================================================

def run_experiment(name, new_cols):

    print("=" * 60)
    print("当前实验：", name)
    print("=" * 60)

    # 原始特征与新增特征拼接
    X_train_new = pd.concat(
        [X_train, train_missing[new_cols]],
        axis=1
    )

    X_val_new = pd.concat(
        [X_val, val_missing[new_cols]],
        axis=1
    )

    print("新增特征：", new_cols)
    print("新增特征数量：", len(new_cols))
    print("总特征数量：", X_train_new.shape[1])

    # --------------------------------------------------
    # 9.1 创建模型
    # 参数与 V1 完全一致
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
    # 9.2 模型训练
    # --------------------------------------------------

    start_time = time.time()

    model.fit(
        X_train_new,
        y_train,

        eval_set=[
            (X_val_new, y_val)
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
    # 9.3 验证集预测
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
    # 9.4 计算评价指标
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
    # 9.5 输出实验结果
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
    # 9.6 特征重要性分析
    # --------------------------------------------------

    importance = pd.DataFrame({

        "feature": X_train_new.columns,

        "importance": model.booster_.feature_importance(
            importance_type="gain"
        )
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance["rank"] = importance.index + 1

    print("\n新增缺失值特征的重要性：")

    print(
        importance[
            importance["feature"].isin(new_cols)
        ].to_string(index=False)
    )

    importance.to_csv(
        BASE_DIR / f"lightgbm_{name}_importance.csv",
        index=False
    )

    # --------------------------------------------------
    # 9.7 保存模型
    # --------------------------------------------------

    model.booster_.save_model(
        str(BASE_DIR / f"lightgbm_{name}_model.txt"),
        num_iteration=model.best_iteration_
    )

    # 保存训练过程
    history = pd.DataFrame(
        model.evals_result_["valid_0"]
    )

    history.index = history.index + 1

    history.to_csv(
        BASE_DIR / f"lightgbm_{name}_history.csv",
        index_label="iteration"
    )

    # --------------------------------------------------
    # 9.8 返回实验结果
    # --------------------------------------------------

    return {
        "model": name,
        "added_features": len(new_cols),
        "feature_count": X_train_new.shape[1],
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
# 10. 运行两种实验
# ==================================================

for name, cols in experiments.items():

    result = run_experiment(name, cols)

    results.append(result)

v3_results = pd.DataFrame(results)

# ==================================================
# 11. 读取 V1 实验结果
# ==================================================

baseline = pd.read_csv(
    BASE_DIR / "lightgbm_v1_metrics.csv"
)

baseline["added_features"] = 0

comparison = pd.concat(
    [baseline, v3_results],
    ignore_index=True
)

# ==================================================
# 12. 计算相对于 V1 的变化
# ==================================================

comparison["ap_change"] = (
    comparison["ap"]
    - baseline["ap"].iloc[0]
)

comparison["f1_change"] = (
    comparison["f1"]
    - baseline["f1"].iloc[0]
)

comparison["recall_change"] = (
    comparison["recall"]
    - baseline["recall"].iloc[0]
)

# ==================================================
# 13. 输出最终实验对比
# ==================================================

show_cols = [
    "model",
    "added_features",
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
print("LightGBM V1 与 V3 实验对比")
print("=" * 80)

print(
    comparison[show_cols]
    .round(6)
    .to_string(index=False)
)

best = comparison.loc[
    comparison["ap"].idxmax()
]

print("=" * 60)
print("当前最优方案")
print("=" * 60)

print("模型名称：", best["model"])
print("特征数量：", best["feature_count"])
print("AP：", best["ap"])
print("F1：", best["f1"])
print("Recall：", best["recall"])
print("AP变化：", best["ap_change"])

# ==================================================
# 14. 保存实验结果
# ==================================================

comparison.to_csv(
    BASE_DIR / "lightgbm_v3_comparison.csv",
    index=False
)

print("=" * 60)
print("V3 全部实验完成")
print("实验结果已保存")
print("原始数据未被修改")
print("测试集未参与实验")
print("=" * 60)