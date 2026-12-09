import time
from pathlib import Path

import numpy as np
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
    roc_curve,
    confusion_matrix,
    auc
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

# ==================================================
# 2. 保留 V6-B 金额特征
# ==================================================

def build_amount_features(data):

    amount = data["TransactionAmt"].astype("float64")

    features = pd.DataFrame(index=data.index)

    features["amt_log"] = np.log1p(amount)

    features["amt_bin"] = pd.cut(
        amount,
        bins=[
            0, 10, 25, 50, 100,
            250, 500, 1000, np.inf
        ],
        labels=False,
        right=False
    )

    milli = np.rint(amount * 1000)

    features["amt_fraction"] = (
        milli % 1000
    ) / 1000

    features["amt_has_subcent"] = (
        (milli % 10 != 0)
        .astype("float32")
        .where(amount.notna())
    )

    features["amt_mod10"] = (
        milli % 10000
    ) / 1000

    features["amt_mod100"] = (
        milli % 100000
    ) / 1000

    return features


# ==================================================
# 3. 构建新的时间特征
# ==================================================

def build_time_features(data):

    dt = data["TransactionDT"]

    features = pd.DataFrame(index=data.index)

    # 相对小时
    features["hour"] = (
        dt // 3600
    ) % 24

    # 七天周期中的相对位置
    features["day_in_week"] = (
        dt // 86400
    ) % 7

    # 小时周期编码
    features["hour_sin"] = np.sin(
        2 * np.pi * features["hour"] / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * features["hour"] / 24
    )

    # 七天周期编码
    features["day_sin"] = np.sin(
        2 * np.pi *
        features["day_in_week"] / 7
    )

    features["day_cos"] = np.cos(
        2 * np.pi *
        features["day_in_week"] / 7
    )

    return features


# ==================================================
# 4. 生成金额和时间特征
# ==================================================

train_amount = build_amount_features(X_train)
val_amount = build_amount_features(X_val)

train_time = build_time_features(X_train)
val_time = build_time_features(X_val)

print("=" * 60)
print("新增时间特征示例")
print("=" * 60)

example = pd.concat(
    [
        X_train[["TransactionDT"]],
        train_time
    ],
    axis=1
)

print(example.head(20).to_string(index=False))

print("\n时间特征统计：")

print(
    train_time.describe()
    .round(4)
    .to_string()
)

# ==================================================
# 5. 识别原始类别特征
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
# 6. 统一类别编码
# ==================================================

for col in categorical_cols:

    X_train[col] = X_train[col].astype(
        "category"
    )

    X_val[col] = pd.Categorical(
        X_val[col],
        categories=X_train[col].cat.categories
    )

# ==================================================
# 7. 拼接 V6-B 基础特征
# ==================================================

X_train_base = pd.concat(
    [X_train, train_amount],
    axis=1
)

X_val_base = pd.concat(
    [X_val, val_amount],
    axis=1
)

assert X_train_base.shape[1] == 438

print("V6-B基础特征数量：", X_train_base.shape[1])

# ==================================================
# 8. 设置实验方案
# ==================================================

experiments = {

    "V7_A": [
        "hour",
        "day_in_week"
    ],

    "V7_B": train_time.columns.tolist()
}

results = []
decision_results = []

# ==================================================
# 9. 定义评价函数
# ==================================================

def evaluate(y_true, scores, threshold):

    pred = (scores >= threshold).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,

        "accuracy": accuracy_score(
            y_true, pred
        ),

        "precision": precision_score(
            y_true, pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, pred, zero_division=0
        ),

        "f1": f1_score(
            y_true, pred, zero_division=0
        ),

        "fpr": fp / (fp + tn),

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


# ==================================================
# 10. 定义分类阈值搜索函数
# ==================================================

def find_best_thresholds(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            scores
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0
    )

    best_f1_index = np.argmax(f1)

    best_f1_threshold = thresholds[
        best_f1_index
    ]

    # FPR不超过1%的最优阈值
    fpr, tpr, roc_thresholds = roc_curve(
        y_true,
        scores,
        drop_intermediate=False
    )

    valid = np.flatnonzero(
        fpr <= 0.01
    )

    best_recall = tpr[valid].max()

    candidates = valid[
        tpr[valid] == best_recall
    ]

    best_fpr_index = candidates[
        np.argmin(fpr[candidates])
    ]

    return {
        "default": 0.5,

        "max_f1": float(
            best_f1_threshold
        ),

        "fpr_le_1pct": float(
            roc_thresholds[best_fpr_index]
        )
    }


# ==================================================
# 11. 定义模型训练函数
# ==================================================

def run_experiment(name, new_cols):

    print("=" * 60)
    print("当前实验：", name)
    print("=" * 60)

    X_train_new = pd.concat(
        [X_train_base, train_time[new_cols]],
        axis=1
    )

    X_val_new = pd.concat(
        [X_val_base, val_time[new_cols]],
        axis=1
    )

    print("新增时间特征：", new_cols)
    print("特征总数量：", X_train_new.shape[1])

    # --------------------------------------------------
    # 11.1 创建模型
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
    # 11.2 模型训练
    # --------------------------------------------------

    start = time.time()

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

    train_seconds = time.time() - start

    # --------------------------------------------------
    # 11.3 获取验证集预测分数
    # --------------------------------------------------

    y_prob = model.predict_proba(
        X_val_new,
        num_iteration=model.best_iteration_
    )[:, 1]

    ap = average_precision_score(
        y_val,
        y_prob
    )

    roc_auc = roc_auc_score(
        y_val,
        y_prob
    )

    p, r, _ = precision_recall_curve(
        y_val,
        y_prob
    )

    pr_auc = auc(r, p)

    # --------------------------------------------------
    # 11.4 分类阈值优化
    # --------------------------------------------------

    thresholds = find_best_thresholds(
        y_val,
        y_prob
    )

    for strategy, threshold in thresholds.items():

        row = evaluate(
            y_val,
            y_prob,
            threshold
        )

        row.update({
            "model": name,
            "strategy": strategy,
            "ap": ap,
            "roc_auc": roc_auc
        })

        decision_results.append(row)

    # --------------------------------------------------
    # 11.5 固定阈值0.5的评价结果
    # --------------------------------------------------

    result = evaluate(
        y_val,
        y_prob,
        threshold=0.5
    )

    result.update({

        "model": name,

        "added_features": 6 + len(new_cols),

        "added_time_features": len(new_cols),

        "feature_count": X_train_new.shape[1],

        "ap": ap,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,

        "best_iteration": model.best_iteration_,

        "train_seconds": train_seconds
    })

    print("=" * 60)
    print(name, "实验结果")
    print("=" * 60)

    for key, value in result.items():
        print(key, "：", value)

    # --------------------------------------------------
    # 11.6 新增时间特征的重要性
    # --------------------------------------------------

    importance = pd.DataFrame({

        "feature": X_train_new.columns,

        "importance": model.booster_.feature_importance(
            importance_type="gain"
        )
    })

    importance = (
        importance
        .sort_values(
            "importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    importance["rank"] = importance.index + 1

    print("\n新增时间特征的重要性：")

    print(
        importance[
            importance["feature"].isin(new_cols)
        ].to_string(index=False)
    )

    importance.to_csv(
        BASE_DIR /
        f"lightgbm_{name}_importance.csv",
        index=False
    )

    # --------------------------------------------------
    # 11.7 保存模型
    # --------------------------------------------------

    model.booster_.save_model(
        str(
            BASE_DIR /
            f"lightgbm_{name}_model.txt"
        ),

        num_iteration=model.best_iteration_
    )

    # --------------------------------------------------
    # 11.8 保存验证集预测结果
    # --------------------------------------------------

    pd.DataFrame({

        "TransactionID": val_ids,
        "isFraud": y_val,
        "fraud_score": y_prob

    }).to_csv(
        BASE_DIR /
        f"lightgbm_{name}_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # 11.9 保存训练过程
    # --------------------------------------------------

    history = pd.DataFrame(
        model.evals_result_["valid_0"]
    )

    history.index = history.index + 1

    history.to_csv(
        BASE_DIR /
        f"lightgbm_{name}_history.csv",

        index_label="iteration"
    )

    return result


# ==================================================
# 12. 运行实验
# ==================================================

for name, cols in experiments.items():

    result = run_experiment(
        name,
        cols
    )

    results.append(result)


# ==================================================
# 13. 读取之前的实验结果
# ==================================================

previous = pd.read_csv(
    BASE_DIR / "lightgbm_v6_comparison.csv"
)

previous = previous[
    previous["model"].isin([
        "LightGBM_Baseline_V1",
        "V6_B"
    ])
].copy()

previous["added_time_features"] = 0

comparison = pd.concat(
    [
        previous,
        pd.DataFrame(results)
    ],
    ignore_index=True
)

# 相对于V1的提升
v1_ap = previous.loc[
    previous["model"] == "LightGBM_Baseline_V1",
    "ap"
].iloc[0]

# 相对于V6-B的提升
v6_ap = previous.loc[
    previous["model"] == "V6_B",
    "ap"
].iloc[0]

comparison["ap_change_vs_v1"] = (
    comparison["ap"] - v1_ap
)

comparison["ap_change_vs_v6"] = (
    comparison["ap"] - v6_ap
)

# ==================================================
# 14. 输出模型性能对比
# ==================================================

show_cols = [
    "model",
    "added_time_features",
    "feature_count",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "ap",
    "ap_change_vs_v6",
    "train_seconds"
]

print("=" * 100)
print("V1、V6与V7模型对比")
print("=" * 100)

print(
    comparison[show_cols]
    .round(6)
    .to_string(index=False)
)

comparison.to_csv(
    BASE_DIR / "lightgbm_v7_comparison.csv",
    index=False
)

# ==================================================
# 15. 对比阈值优化结果
# ==================================================

previous_decisions = pd.read_csv(
    BASE_DIR /
    "lightgbm_v6_decision_comparison.csv"
)

previous_decisions = previous_decisions[
    previous_decisions["model"].isin([
        "V1",
        "V6_B"
    ])
]

decision_comparison = pd.concat(
    [
        previous_decisions,
        pd.DataFrame(decision_results)
    ],
    ignore_index=True
)

decision_cols = [
    "model",
    "threshold",
    "precision",
    "recall",
    "f1",
    "fpr",
    "ap",
    "tp",
    "fp",
    "fn"
]

for strategy in [
    "max_f1",
    "fpr_le_1pct"
]:

    print("=" * 100)
    print("决策策略：", strategy)
    print("=" * 100)

    subset = decision_comparison[
        decision_comparison["strategy"] == strategy
    ]

    print(
        subset[decision_cols]
        .round(6)
        .to_string(index=False)
    )

decision_comparison.to_csv(
    BASE_DIR /
    "lightgbm_v7_decision_comparison.csv",
    index=False
)

# ==================================================
# 16. 确定当前最优模型
# ==================================================

best = comparison.loc[
    comparison["ap"].idxmax()
]

print("=" * 60)
print("当前AP最优模型")
print("=" * 60)

print("模型：", best["model"])
print("特征数量：", best["feature_count"])
print("AP：", best["ap"])

print(
    "相对于V1的AP变化：",
    best["ap_change_vs_v1"]
)

print(
    "相对于V6-B的AP变化：",
    best["ap_change_vs_v6"]
)

print("=" * 60)
print("V7全部实验完成")
print("实验结果已保存")
print("原始数据未被修改")
print("测试集未参与实验")
print("=" * 60)