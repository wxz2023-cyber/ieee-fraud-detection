from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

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

y_val = val["isFraud"].to_numpy(dtype="int8")

amount = val["TransactionAmt"].to_numpy(
    dtype="float64"
)

assert train["TransactionID"].is_unique
assert val["TransactionID"].is_unique

assert not train["TransactionID"].isin(
    val["TransactionID"]
).any()

assert (
    train["TransactionDT"].max()
    < val["TransactionDT"].min()
)

assert np.isin(y_val, [0, 1]).all()
assert np.isfinite(amount).all()
assert (amount >= 0).all()

X_train = train.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

X_val = val.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

assert X_train.columns.equals(X_val.columns)
assert X_train.shape[1] == 432


# ==================================================
# 2. 恢复金额特征
# ==================================================

def build_amount_features(data):

    amount = data["TransactionAmt"].astype(
        "float64"
    )

    features = pd.DataFrame(
        index=data.index
    )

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


val_amount = build_amount_features(X_val)


# ==================================================
# 3. 恢复类别特征编码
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

    X_train[col] = (
        X_train[col]
        .astype("string")
        .astype("category")
    )

    categories = X_train[col].cat.categories

    values = X_val[col].astype("string")

    # 未知类别明确转换为缺失值
    values = values.where(
        values.isin(categories),
        pd.NA
    )

    X_val[col] = pd.Categorical(
        values,
        categories=categories
    )

print("类别特征处理完成")


# ==================================================
# 4. 恢复E1历史行为特征
# ==================================================

val_history = pd.read_parquet(
    BASE_DIR /
    "v9_val_history_features.parquet"
)

val_history = val_history.set_index(
    "TransactionID"
)

assert val_history.index.is_unique

assert len(val_history) == len(val_ids)

assert val_history.index.difference(
    pd.Index(val_ids)
).empty

val_history = (
    val_history.loc[val_ids]
    .reset_index(drop=True)
)

e1_cols = [
    col for col in val_history.columns
    if col.startswith("E1_")
]

assert len(e1_cols) == 8


# ==================================================
# 5. 恢复三套验证集特征
# ==================================================

X_val_v1 = X_val

X_val_v6 = pd.concat(
    [
        X_val,
        val_amount
    ],
    axis=1
)

X_val_v9 = pd.concat(
    [
        X_val_v6,
        val_history[e1_cols]
    ],
    axis=1
)

assert X_val_v1.shape[1] == 432
assert X_val_v6.shape[1] == 438
assert X_val_v9.shape[1] == 446

feature_sets = {

    "XGB_A": X_val_v1,

    "XGB_B": X_val_v6,

    "XGB_C": X_val_v9,

    "XGB_D": X_val_v9
}


# ==================================================
# 6. 构建E6代理实体分组
# ==================================================

def build_entity(data, columns):

    entity = None

    for col in columns:

        value = data[col].astype("string")

        part = (
            value.str.len().astype("string")
            + ":"
            + value
        )

        if entity is None:

            entity = part

        else:

            entity = entity + "|" + part

    valid = data[columns].notna().all(axis=1)

    return entity.where(valid, pd.NA)


e6_fields = [
    "card1",
    "card2",
    "addr1",
    "P_emaildomain"
]

train_entity = build_entity(
    train,
    e6_fields
)

val_entity = build_entity(
    val,
    e6_fields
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
        valid
        & (support >= 1)
        & (support <= 4)
    ),

    "medium": (
        valid
        & (support >= 5)
        & (support <= 19)
    ),

    "head": valid & (support >= 20),

    "missing": ~valid
}

assert sum(
    mask.sum()
    for mask in groups.values()
) == len(val)


# ==================================================
# 7. 定义统一评价函数
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


def evaluate(y, scores, amt, threshold):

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
            amt[(y == 1) & pred].sum(),
            amt[y == 1].sum()
        ),

        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


# ==================================================
# 8. 搜索最优业务阈值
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

        "f1": 2 * tp / (
            2 * tp + fp + fn
        ),

        "fpr": fp / negative
    })

    strategies = {
        "default": 0.5
    }

    # 最大F1策略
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
# 9. 初始化实验结果
# ==================================================

results = []

summary_results = []

group_results = []

check_results = []

corrected_predictions = {}

old_summary = pd.read_csv(
    BASE_DIR / "xgboost_summary.csv"
).set_index("model")

assert old_summary.index.is_unique


# ==================================================
# 10. 重新加载模型并预测
# ==================================================

for name, X_va in feature_sets.items():

    print("=" * 70)
    print("当前修复模型：", name)
    print("=" * 70)

    model = xgb.XGBClassifier()

    model.load_model(
        str(
            BASE_DIR / f"{name}_model.json"
        )
    )

    booster = model.get_booster()

    booster.set_param({
        "device": "cpu",
        "nthread": 10
    })

    assert booster.feature_names == (
        X_va.columns.tolist()
    )

    best_iteration = model.best_iteration

    best_score = float(model.best_score)

    assert (
        booster.num_boosted_rounds()
        >= best_iteration + 1
    )

    # ----------------------------------------------
    # 10.1 构建DMatrix
    # ----------------------------------------------

    dval = xgb.DMatrix(

        X_va,

        enable_categorical=True,

        nthread=10
    )

    # ----------------------------------------------
    # 10.2 使用显式预测接口
    # ----------------------------------------------

    scores = booster.predict(

        dval,

        iteration_range=(
            0,
            best_iteration + 1
        )
    ).astype("float64")

    assert len(scores) == len(y_val)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    # ----------------------------------------------
    # 10.3 检查AP一致性
    # ----------------------------------------------

    ap = average_precision_score(
        y_val,
        scores
    )

    gap = abs(ap - best_score)

    old_ap = float(
        old_summary.loc[name, "ap"]
    )

    print("原始预测AP：", old_ap)
    print("训练最佳AP：", best_score)
    print("修正预测AP：", ap)
    print("绝对误差：", gap)

    if gap >= 1e-5:

        raise RuntimeError(
            f"{name} 的AP一致性检查未通过"
        )

    print("AP一致性检查：通过")

    check_results.append({

        "model": name,

        "old_ap": old_ap,

        "training_ap": best_score,

        "corrected_ap": ap,

        "absolute_gap": gap,

        "ap_change": ap - old_ap
    })

    # ----------------------------------------------
    # 10.4 计算排序指标
    # ----------------------------------------------

    roc_auc = roc_auc_score(
        y_val,
        scores
    )

    p, r, _ = precision_recall_curve(
        y_val,
        scores
    )

    pr_auc = auc(r, p)

    thresholds = find_best_thresholds(
        y_val,
        scores
    )

    summary = {

        "model": name,

        "feature_count": X_va.shape[1],

        "max_depth": old_summary.loc[
            name, "max_depth"
        ],

        "ap": ap,

        "roc_auc": roc_auc,

        "pr_auc": pr_auc,

        "best_iteration": best_iteration + 1,

        "train_seconds": old_summary.loc[
            name, "train_seconds"
        ]
    }

    prefixes = {

        "max_f1": "max_f1",

        "precision_ge_80": "p80",

        "fpr_le_1pct": "fpr1"
    }

    # ----------------------------------------------
    # 10.5 重新计算业务指标
    # ----------------------------------------------

    for strategy, threshold in thresholds.items():

        result = evaluate(
            y_val,
            scores,
            amount,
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

    summary.setdefault(
        "p80_recall",
        np.nan
    )

    summary_results.append(summary)

    # ----------------------------------------------
    # 10.6 重新评价冷启动和长尾群体
    # ----------------------------------------------

    threshold = thresholds["fpr_le_1pct"]

    for group_name, mask in groups.items():

        y_group = y_val[mask]

        group_scores = scores[mask]

        result = evaluate(

            y_group,

            group_scores,

            amount[mask],

            threshold
        )

        group_ap = np.nan
        group_auc = np.nan

        if len(np.unique(y_group)) == 2:

            group_ap = average_precision_score(
                y_group,
                group_scores
            )

            group_auc = roc_auc_score(
                y_group,
                group_scores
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
    # 10.7 暂存修正后的预测结果
    # ----------------------------------------------

    corrected_predictions[name] = pd.DataFrame({

        "TransactionID": val_ids,

        "isFraud": y_val,

        "fraud_score": scores
    })

    print("当前模型重新评价完成")


# ==================================================
# 11. 全部检查通过后保存修正结果
# ==================================================

assert len(check_results) == 4

for name, predictions in corrected_predictions.items():

    predictions.to_csv(

        BASE_DIR /
        f"{name}_predictions_corrected.csv",

        index=False
    )

check_report = pd.DataFrame(
    check_results
)

check_report.to_csv(

    BASE_DIR /
    "xgboost_fix_check_report.csv",

    index=False
)

pd.DataFrame(results).to_csv(

    BASE_DIR /
    "xgboost_comparison_corrected.csv",

    index=False
)

xgb_summary = pd.DataFrame(
    summary_results
)

xgb_summary.to_csv(

    BASE_DIR /
    "xgboost_summary_corrected.csv",

    index=False
)

pd.DataFrame(group_results).to_csv(

    BASE_DIR /
    "xgboost_group_report_corrected.csv",

    index=False
)


# ==================================================
# 12. 输出修正前后的AP对比
# ==================================================

print("=" * 100)

print("XGBoost修正前后AP对比")

print("=" * 100)

print(
    check_report.round(8).to_string(index=False)
)


# ==================================================
# 13. 输出XGBoost综合评价
# ==================================================

show_cols = [

    "model",

    "ap",

    "roc_auc",

    "max_f1_f1",

    "p80_recall",

    "fpr1_recall",

    "fpr1_amount_recall"
]

print("=" * 100)

print("修正后的XGBoost模型排行榜")

print("=" * 100)

print(

    xgb_summary[show_cols]

    .sort_values(
        "fpr1_recall",
        ascending=False
    )

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 14. 与LightGBM重新比较
# ==================================================

lgb_summary = pd.read_csv(

    BASE_DIR /
    "lightgbm_v10_summary.csv"
)

comparison = pd.concat(

    [
        lgb_summary,
        xgb_summary
    ],

    ignore_index=True
)

comparison = comparison.sort_values(

    ["fpr1_recall", "ap"],

    ascending=False
)

comparison.to_csv(

    BASE_DIR /
    "lgb_xgb_summary_corrected.csv",

    index=False
)

print("=" * 100)

print("修正后的LightGBM与XGBoost综合排行榜")

print("=" * 100)

print(

    comparison[show_cols]

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 15. 重新比较冷启动与长尾群体
# ==================================================

lgb_groups = pd.read_csv(

    BASE_DIR /
    "lightgbm_v10_group_comparison.csv"
)

group_comparison = pd.concat(

    [
        lgb_groups,
        pd.DataFrame(group_results)
    ],

    ignore_index=True
)

group_comparison.to_csv(

    BASE_DIR /
    "lgb_xgb_group_comparison_corrected.csv",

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

    print("=" * 100)

    print("E6分组对比：", group_name)

    print("=" * 100)

    print(

        subset[[

            "model",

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
# 16. 实验完成
# ==================================================

print("=" * 60)

print("XGBoost预测修复全部完成")

print("四个模型均通过AP一致性检查")

print("没有重新训练模型")

print("原始模型及预测文件均已保留")

print("修正后的评价结果已保存")

print("测试集未参与实验")

print("=" * 60)