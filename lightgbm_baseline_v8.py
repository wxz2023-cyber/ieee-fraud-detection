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

print("训练集维度：", X_train.shape)
print("验证集维度：", X_val.shape)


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


train_amount = build_amount_features(X_train)
val_amount = build_amount_features(X_val)


# ==================================================
# 3. 定义特征交叉函数
# ==================================================

def cross_feature(left, right):

    left = left.astype("string")
    right = right.astype("string")

    # 使用长度前缀区分不同的字段组合
    result = (
        left.str.len().astype("string")
        + ":"
        + left
        + "|"
        + right
    )

    return result


# ==================================================
# 4. 构建12个交叉特征
# ==================================================

def build_cross_features(data, amount_features):

    features = pd.DataFrame(index=data.index)

    amount_bin = amount_features["amt_bin"]

    hour = (
        data["TransactionDT"] // 3600
    ) % 24

    # --------------------------------------------------
    # 4.1 属性交叉
    # --------------------------------------------------

    features["cross_card1_card2"] = cross_feature(
        data["card1"],
        data["card2"]
    )

    features["cross_card1_addr1"] = cross_feature(
        data["card1"],
        data["addr1"]
    )

    features["cross_card2_addr1"] = cross_feature(
        data["card2"],
        data["addr1"]
    )

    features["cross_card1_device"] = cross_feature(
        data["card1"],
        data["DeviceInfo"]
    )

    features["cross_card1_email"] = cross_feature(
        data["card1"],
        data["P_emaildomain"]
    )

    features["cross_email_pair"] = cross_feature(
        data["P_emaildomain"],
        data["R_emaildomain"]
    )

    # --------------------------------------------------
    # 4.2 交易行为交叉
    # --------------------------------------------------

    features["cross_card1_amt"] = cross_feature(
        data["card1"],
        amount_bin
    )

    features["cross_card2_amt"] = cross_feature(
        data["card2"],
        amount_bin
    )

    features["cross_addr1_amt"] = cross_feature(
        data["addr1"],
        amount_bin
    )

    features["cross_product_amt"] = cross_feature(
        data["ProductCD"],
        amount_bin
    )

    features["cross_card1_hour"] = cross_feature(
        data["card1"],
        hour
    )

    features["cross_product_hour"] = cross_feature(
        data["ProductCD"],
        hour
    )

    return features


# ==================================================
# 5. 生成训练集与验证集交叉特征
# ==================================================

train_cross = build_cross_features(
    X_train,
    train_amount
)

val_cross = build_cross_features(
    X_val,
    val_amount
)

print("=" * 60)
print("新增交叉特征示例")
print("=" * 60)

print(
    train_cross.head(10).to_string()
)


# ==================================================
# 6. 分析交叉特征的类别数量
# ==================================================

cross_statistics = []

for col in train_cross.columns:

    train_unique = train_cross[col].nunique()

    val_unique = val_cross[col].nunique()

    known_categories = train_cross[col].dropna().unique()

    unseen_mask = (
        val_cross[col].notna()
        & ~val_cross[col].isin(known_categories)
    )

    cross_statistics.append({

        "feature": col,

        "train_unique": train_unique,

        "val_unique": val_unique,

        "train_missing_rate": (
            train_cross[col].isna().mean()
        ),

        "val_missing_rate": (
            val_cross[col].isna().mean()
        ),

        "val_unseen_count": unseen_mask.sum(),

        "val_unseen_rate": unseen_mask.mean()

    })

cross_report = pd.DataFrame(cross_statistics)

print("=" * 60)
print("交叉特征统计")
print("=" * 60)

print(
    cross_report.round(6).to_string(index=False)
)

cross_report.to_csv(
    BASE_DIR / "v8_cross_statistics.csv",
    index=False
)


# ==================================================
# 7. 识别原始类别特征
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
# 8. 原始类别特征编码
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
# 9. 交叉特征类别编码
# ==================================================

for col in train_cross.columns:

    train_cross[col] = train_cross[col].astype(
        "category"
    )

    val_cross[col] = pd.Categorical(
        val_cross[col],
        categories=train_cross[col].cat.categories
    )


# ==================================================
# 10. 拼接 V6-B 基础特征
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


# ==================================================
# 11. 定义实验方案
# ==================================================

experiments = {

    "V8_A": [
        "cross_card1_card2",
        "cross_card1_addr1",
        "cross_card2_addr1",
        "cross_card1_device",
        "cross_card1_email",
        "cross_email_pair"
    ],

    "V8_B": train_cross.columns.tolist()
}

results = []
decision_results = []


# ==================================================
# 12. 定义评价函数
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
# 13. 分类阈值优化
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

    best_f1_threshold = thresholds[
        np.argmax(f1)
    ]

    # FPR不超过1%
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
# 14. 模型训练函数
# ==================================================

def run_experiment(name, new_cols):

    print("=" * 60)
    print("当前实验：", name)
    print("=" * 60)

    X_train_new = pd.concat(
        [X_train_base, train_cross[new_cols]],
        axis=1
    )

    X_val_new = pd.concat(
        [X_val_base, val_cross[new_cols]],
        axis=1
    )

    # 原始类别特征 + 新增交叉类别特征
    current_categorical_cols = (
        categorical_cols + new_cols
    )

    print("新增交叉特征：", new_cols)
    print("总特征数量：", X_train_new.shape[1])

    # --------------------------------------------------
    # 14.1 创建模型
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
    # 14.2 训练模型
    # --------------------------------------------------

    start = time.time()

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

    train_seconds = time.time() - start

    # --------------------------------------------------
    # 14.3 获取预测分数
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
    # 14.4 阈值优化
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
    # 14.5 固定阈值评价
    # --------------------------------------------------

    result = evaluate(
        y_val,
        y_prob,
        threshold=0.5
    )

    result.update({

        "model": name,

        "added_features": 6 + len(new_cols),

        "added_cross_features": len(new_cols),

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
    # 14.6 特征重要性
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

    print("\n新增交叉特征的重要性：")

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
    # 14.7 保存模型
    # --------------------------------------------------

    model.booster_.save_model(

        str(
            BASE_DIR /
            f"lightgbm_{name}_model.txt"
        ),

        num_iteration=model.best_iteration_
    )

    # --------------------------------------------------
    # 14.8 保存预测结果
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
    # 14.9 保存训练过程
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
# 15. 依次运行两个实验
# ==================================================

for name, cols in experiments.items():

    result = run_experiment(
        name,
        cols
    )

    results.append(result)


# ==================================================
# 16. 读取之前的实验结果
# ==================================================

previous = pd.read_csv(
    BASE_DIR / "lightgbm_v7_comparison.csv"
)

previous["added_cross_features"] = 0

comparison = pd.concat(

    [
        previous,
        pd.DataFrame(results)
    ],

    ignore_index=True
)

v1_ap = previous.loc[
    previous["model"] == "LightGBM_Baseline_V1",
    "ap"
].iloc[0]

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
# 17. 输出模型对比
# ==================================================

show_cols = [

    "model",
    "added_cross_features",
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
print("V1、V6、V7与V8模型对比")
print("=" * 100)

print(
    comparison[show_cols]
    .round(6)
    .to_string(index=False)
)

comparison.to_csv(
    BASE_DIR / "lightgbm_v8_comparison.csv",
    index=False
)


# ==================================================
# 18. 阈值优化结果对比
# ==================================================

previous_decisions = pd.read_csv(

    BASE_DIR /
    "lightgbm_v7_decision_comparison.csv"
)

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
    "lightgbm_v8_decision_comparison.csv",

    index=False
)


# ==================================================
# 19. 确定当前最优模型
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
print("V8全部实验完成")
print("实验结果已保存")
print("原始数据未被修改")
print("测试集未参与实验")
print("=" * 60)