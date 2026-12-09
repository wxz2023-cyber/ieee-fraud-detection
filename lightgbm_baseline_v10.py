import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    auc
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

train_ids = train["TransactionID"].to_numpy()
val_ids = val["TransactionID"].to_numpy()

y_train = train["isFraud"].to_numpy(dtype="int8")
y_val = val["isFraud"].to_numpy(dtype="int8")

val_amount_raw = val["TransactionAmt"].to_numpy(
    dtype="float64"
)

assert train["TransactionID"].is_unique
assert val["TransactionID"].is_unique

assert train["TransactionDT"].max() < (
    val["TransactionDT"].min()
)

assert np.isin(y_train, [0, 1]).all()
assert np.isin(y_val, [0, 1]).all()
assert np.isfinite(val_amount_raw).all()
assert (val_amount_raw >= 0).all()


# ==================================================
# 2. 读取V9已经保存的历史行为特征
# ==================================================

def load_history(filename, ids):

    history = pd.read_parquet(
        BASE_DIR / filename
    )

    history = history.set_index(
        "TransactionID",
        verify_integrity=True
    )

    assert len(history) == len(ids)

    assert history.index.difference(
        pd.Index(ids)
    ).empty

    return history.loc[ids].reset_index(drop=True)


train_history = load_history(
    "v9_train_history_features.parquet",
    train_ids
)

val_history = load_history(
    "v9_val_history_features.parquet",
    val_ids
)

e1_cols = [
    col for col in train_history.columns
    if col.startswith("E1_")
]

assert len(e1_cols) == 8
assert train_history.columns.equals(
    val_history.columns
)

print("历史行为特征读取完成")
print("E1历史特征：", e1_cols)


# ==================================================
# 3. 构建E6固定历史支持度分组
# ==================================================

def build_entity(data, columns):

    first = data[columns[0]].astype("string")

    entity = (
        first.str.len().astype("string")
        + ":"
        + first
    )

    for col in columns[1:]:

        value = data[col].astype("string")

        entity = (
            entity
            + "|"
            + value.str.len().astype("string")
            + ":"
            + value
        )

    valid = data[columns].notna().all(axis=1)

    return entity.where(valid, pd.NA)


e6_fields = [
    "card1",
    "card2",
    "addr1",
    "P_emaildomain"
]

train_entity = build_entity(
    train, e6_fields
)

val_entity = build_entity(
    val, e6_fields
)

train_counts = train_entity.value_counts()

support = (
    val_entity.map(train_counts)
    .fillna(0)
    .to_numpy(dtype="int64")
)

valid = val_entity.notna().to_numpy()

groups = {

    "cold_start": valid & (support == 0),

    "long_tail": (
        valid & (support >= 1) & (support <= 4)
    ),

    "medium": (
        valid & (support >= 5) & (support <= 19)
    ),

    "head": valid & (support >= 20),

    "missing": ~valid
}

assert sum(mask.sum() for mask in groups.values()) == len(val)

print("E6分组数量：")

for name, mask in groups.items():

    print(name, "：", mask.sum())


# ==================================================
# 4. 保留V6-B的金额特征
# ==================================================

def build_amount_features(data):

    amount = data["TransactionAmt"].astype(
        "float64"
    )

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
# 5. 处理原始特征
# ==================================================

X_train = train.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

X_val = val.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

assert X_train.columns.equals(X_val.columns)
assert X_train.shape[1] == 432

train_amount = build_amount_features(X_train)
val_amount = build_amount_features(X_val)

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

for col in [
    "card1", "card2", "card3",
    "card5", "addr1", "addr2"
]:

    if (
        col in X_train.columns
        and col not in categorical_cols
    ):

        categorical_cols.append(col)

for col in categorical_cols:

    X_train[col] = X_train[col].astype(
        "category"
    )

    X_val[col] = pd.Categorical(
        X_val[col],
        categories=X_train[col].cat.categories
    )


# ==================================================
# 6. 构建两套特征方案
# ==================================================

# V6-B：原始特征 + 金额特征
X_train_v6 = pd.concat(
    [X_train, train_amount],
    axis=1
)

X_val_v6 = pd.concat(
    [X_val, val_amount],
    axis=1
)

# V9-A：V6-B + E1历史行为特征
X_train_v9 = pd.concat(
    [X_train_v6, train_history[e1_cols]],
    axis=1
)

X_val_v9 = pd.concat(
    [X_val_v6, val_history[e1_cols]],
    axis=1
)

assert X_train_v6.shape[1] == 438
assert X_train_v9.shape[1] == 446

feature_sets = {

    "V6B": (
        X_train_v6,
        X_val_v6
    ),

    "V9A": (
        X_train_v9,
        X_val_v9
    )
}


# ==================================================
# 7. 定义基础超参数
# ==================================================

base_params = {

    "objective": "binary",
    "metric": "average_precision",

    "n_estimators": 1500,
    "learning_rate": 0.05,

    "num_leaves": 31,
    "min_child_samples": 20,
    "max_bin": 127,

    "class_weight": None,

    "device_type": "cpu",
    "n_jobs": 10,

    "force_col_wise": True,

    "random_state": 42,
    "verbosity": -1
}


# ==================================================
# 8. 定义四种参数优化方案
# ==================================================

parameter_sets = {

    # 增加最大训练轮数
    "T1": {},

    # 增加决策树叶子数量
    "T2": {
        "num_leaves": 63
    },

    # 加强叶子节点样本数量约束
    "T3": {
        "min_child_samples": 100
    },

    # 降低学习率，同时增加训练轮数
    "T4": {
        "learning_rate": 0.025,
        "n_estimators": 3000
    }
}


# ==================================================
# 9. 定义模型评价函数
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


def evaluate(y, scores, amount, threshold):

    pred = scores >= threshold

    tp = np.sum((y == 1) & pred)
    fp = np.sum((y == 0) & pred)

    fn = np.sum((y == 1) & ~pred)
    tn = np.sum((y == 0) & ~pred)

    return {

        "threshold": threshold,

        "accuracy": safe_divide(
            tp + tn, len(y)
        ),

        "precision": safe_divide(
            tp, tp + fp
        ),

        "recall": safe_divide(
            tp, tp + fn
        ),

        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),

        "fpr": safe_divide(
            fp, fp + tn
        ),

        "amount_recall": safe_divide(
            amount[(y == 1) & pred].sum(),
            amount[y == 1].sum()
        ),

        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


# ==================================================
# 10. 搜索不同业务目标下的分类阈值
# ==================================================

def find_best_thresholds(y, scores):

    order = np.argsort(
        -scores,
        kind="stable"
    )

    sorted_y = y[order]
    sorted_scores = scores[order]

    last = np.r_[
        sorted_scores[:-1] != sorted_scores[1:],
        True
    ]

    tp = np.cumsum(sorted_y == 1)[last]
    fp = np.cumsum(sorted_y == 0)[last]

    positive = np.sum(y == 1)
    negative = np.sum(y == 0)

    fn = positive - tp

    report = pd.DataFrame({

        "threshold": sorted_scores[last],

        "precision": tp / (tp + fp),

        "recall": tp / positive,

        "f1": 2 * tp / (2 * tp + fp + fn),

        "fpr": fp / negative
    })

    strategies = {
        "default": 0.5
    }

    # 最大F1
    best = report.sort_values(
        ["f1", "precision", "threshold"],
        ascending=False
    ).iloc[0]

    strategies["max_f1"] = float(
        best["threshold"]
    )

    # Precision >= 80%
    candidates = report[
        report["precision"] >= 0.80
    ]

    if not candidates.empty:

        best = candidates.sort_values(
            ["recall", "precision", "threshold"],
            ascending=False
        ).iloc[0]

        strategies["precision_ge_80"] = float(
            best["threshold"]
        )

    # FPR <= 1%
    candidates = report[
        report["fpr"] <= 0.01
    ]

    if not candidates.empty:

        best = candidates.sort_values(
            ["recall", "fpr", "threshold"],
            ascending=[False, True, False]
        ).iloc[0]

        strategies["fpr_le_1pct"] = float(
            best["threshold"]
        )

    else:

        strategies["fpr_le_1pct"] = np.inf

    return strategies


# ==================================================
# 11. 初始化实验结果
# ==================================================

results = []

summary_results = []

group_results = []


# ==================================================
# 12. 定义模型训练函数
# ==================================================

def run_experiment(
    feature_name,
    parameter_name,
    X_tr,
    X_va,
    changes
):

    name = (
        f"V10_{feature_name}_{parameter_name}"
    )

    params = base_params.copy()

    params.update(changes)

    print("=" * 70)
    print("当前实验：", name)
    print("特征数量：", X_tr.shape[1])
    print("训练参数：", params)
    print("=" * 70)

    # ----------------------------------------------
    # 12.1 创建与训练模型
    # ----------------------------------------------

    model = lgb.LGBMClassifier(**params)

    start = time.time()

    model.fit(

        X_tr,
        y_train,

        eval_set=[
            (X_va, y_val)
        ],

        categorical_feature=categorical_cols,

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=40,
                first_metric_only=True
            ),

            lgb.log_evaluation(100)
        ]
    )

    train_seconds = time.time() - start

    # ----------------------------------------------
    # 12.2 获取验证集预测结果
    # ----------------------------------------------

    scores = model.predict_proba(
        X_va,
        num_iteration=model.best_iteration_
    )[:, 1]

    assert np.isfinite(scores).all()

    ap = average_precision_score(
        y_val, scores
    )

    roc_auc = roc_auc_score(
        y_val, scores
    )

    p, r, _ = precision_recall_curve(
        y_val, scores
    )

    pr_auc = auc(r, p)

    thresholds = find_best_thresholds(
        y_val, scores
    )

    # ----------------------------------------------
    # 12.3 汇总模型基本信息
    # ----------------------------------------------

    summary = {

        "model": name,

        "feature_set": feature_name,
        "parameter_set": parameter_name,

        "feature_count": X_tr.shape[1],

        "ap": ap,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,

        "n_estimators": params["n_estimators"],
        "learning_rate": params["learning_rate"],
        "num_leaves": params["num_leaves"],
        "min_child_samples": params["min_child_samples"],

        "best_iteration": model.best_iteration_,
        "train_seconds": train_seconds
    }

    prefixes = {

        "max_f1": "max_f1",

        "precision_ge_80": "p80",

        "fpr_le_1pct": "fpr1"
    }

    # ----------------------------------------------
    # 12.4 计算全部业务评价指标
    # ----------------------------------------------

    for strategy, threshold in thresholds.items():

        result = evaluate(
            y_val,
            scores,
            val_amount_raw,
            threshold
        )

        result.update({

            "model": name,
            "strategy": strategy,

            "ap": ap,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc
        })

        results.append(result)

        if strategy in prefixes:

            prefix = prefixes[strategy]

            for metric in [
                "precision",
                "recall",
                "f1",
                "fpr",
                "amount_recall",
                "threshold"
            ]:

                summary[
                    f"{prefix}_{metric}"
                ] = result[metric]

    summary_results.append(summary)

    # ----------------------------------------------
    # 12.5 E6冷启动与长尾分组评价
    # ----------------------------------------------

    threshold = thresholds["fpr_le_1pct"]

    for group_name, mask in groups.items():

        y_group = y_val[mask]
        scores_group = scores[mask]

        result = evaluate(
            y_group,
            scores_group,
            val_amount_raw[mask],
            threshold
        )

        group_ap = np.nan
        group_auc = np.nan

        if len(np.unique(y_group)) == 2:

            group_ap = average_precision_score(
                y_group,
                scores_group
            )

            group_auc = roc_auc_score(
                y_group,
                scores_group
            )

        result.update({

            "scheme": "E6",
            "model": name,
            "group": group_name,

            "transaction_count": len(y_group),
            "fraud_count": int(y_group.sum()),

            "ap": group_ap,
            "roc_auc": group_auc
        })

        group_results.append(result)

    # ----------------------------------------------
    # 12.6 保存模型
    # ----------------------------------------------

    model.booster_.save_model(

        str(
            BASE_DIR /
            f"lightgbm_{name}_model.txt"
        ),

        num_iteration=model.best_iteration_
    )

    # ----------------------------------------------
    # 12.7 保存预测结果
    # ----------------------------------------------

    pd.DataFrame({

        "TransactionID": val_ids,
        "isFraud": y_val,
        "fraud_score": scores

    }).to_csv(

        BASE_DIR /
        f"lightgbm_{name}_predictions.csv",

        index=False
    )

    # ----------------------------------------------
    # 12.8 保存特征重要性
    # ----------------------------------------------

    importance = pd.DataFrame({

        "feature": X_tr.columns,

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

    importance.to_csv(

        BASE_DIR /
        f"lightgbm_{name}_importance.csv",

        index=False
    )

    # ----------------------------------------------
    # 12.9 保存训练过程
    # ----------------------------------------------

    history = pd.DataFrame(
        model.evals_result_["valid_0"]
    )

    history.index = history.index + 1

    history.to_csv(

        BASE_DIR /
        f"lightgbm_{name}_history.csv",

        index_label="iteration"
    )

    print("=" * 70)
    print(name, "实验结果")
    print("=" * 70)

    for key, value in summary.items():

        print(key, "：", value)

    # 每完成一个模型就保存当前结果
    # 避免中途停止时丢失已完成的实验

    pd.DataFrame(results).to_csv(
        BASE_DIR / "lightgbm_v10_comparison.csv",
        index=False
    )

    pd.DataFrame(summary_results).to_csv(
        BASE_DIR / "lightgbm_v10_new_summary.csv",
        index=False
    )

    pd.DataFrame(group_results).to_csv(
        BASE_DIR / "lightgbm_v10_new_groups.csv",
        index=False
    )


# ==================================================
# 13. 依次运行8个模型
# ==================================================

for feature_name, data in feature_sets.items():

    X_tr, X_va = data

    for parameter_name, changes in parameter_sets.items():

        run_experiment(

            feature_name,

            parameter_name,

            X_tr,

            X_va,

            changes
        )


# ==================================================
# 14. 输出V10新模型对比
# ==================================================

v10_summary = pd.DataFrame(
    summary_results
)

show_cols = [

    "model",

    "ap",
    "roc_auc",

    "max_f1_f1",

    "p80_recall",

    "fpr1_recall",
    "fpr1_amount_recall"
]

print("=" * 110)
print("V10超参数优化结果")
print("=" * 110)

print(

    v10_summary[
        show_cols + [
            "best_iteration",
            "train_seconds"
        ]
    ]

    .sort_values(
        "fpr1_recall",
        ascending=False
    )

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 15. 与之前的15个模型进行对比
# ==================================================

previous = pd.read_csv(
    BASE_DIR / "lightgbm_v9_summary.csv",
    float_precision="round_trip"
)

summary = pd.concat(

    [
        previous,
        v10_summary
    ],

    ignore_index=True
)

summary = summary.sort_values(

    ["fpr1_recall", "ap"],

    ascending=False
)

summary.to_csv(

    BASE_DIR /
    "lightgbm_v10_summary.csv",

    index=False
)

print("=" * 110)
print("全部模型综合评价排行榜")
print("=" * 110)

print(

    summary[show_cols]

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 16. 冷启动与长尾效应对比
# ==================================================

previous_groups = pd.read_csv(

    BASE_DIR /
    "lightgbm_v9_group_comparison.csv",

    float_precision="round_trip"
)

group_comparison = pd.concat(

    [
        previous_groups,
        pd.DataFrame(group_results)
    ],

    ignore_index=True
)

group_comparison.to_csv(

    BASE_DIR /
    "lightgbm_v10_group_comparison.csv",

    index=False
)

for group_name in [
    "cold_start",
    "long_tail"
]:

    subset = group_comparison[

        group_comparison["group"] == group_name

    ].sort_values(

        "ap",

        ascending=False
    )

    print("=" * 110)
    print("E6分组对比：", group_name)
    print("=" * 110)

    print(

        subset[[

            "model",

            "transaction_count",
            "fraud_count",

            "precision",
            "recall",
            "f1",
            "fpr",

            "ap",
            "roc_auc",
            "amount_recall"

        ]]

        .round(6)

        .to_string(index=False)
    )


# ==================================================
# 17. 分别寻找各指标最高的模型
# ==================================================

ranking_metrics = {

    "ap": "最高AP",

    "roc_auc": "最高ROC-AUC",

    "max_f1_f1": "最高F1",

    "p80_recall": "80%精确率约束下最高Recall",

    "fpr1_recall": "1%误报约束下最高Recall",

    "fpr1_amount_recall": "对应最高金额Recall"
}

for metric, title in ranking_metrics.items():

    valid = summary.dropna(
        subset=[metric]
    )

    if valid.empty:

        continue

    best = valid.loc[
        valid[metric].idxmax()
    ]

    print("=" * 60)

    print(title)

    print("模型：", best["model"])

    print("指标：", best[metric])


# ==================================================
# 18. 实验完成
# ==================================================

print("=" * 60)

print("V10超参数优化全部完成")

print("新增模型数量：", len(v10_summary))

print("参与综合评价模型数量：", len(summary))

print("历史行为特征直接复用V9结果")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验结果已保存")

print("=" * 60)