import argparse
import time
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
# 1. 设置运行设备
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--device",
    choices=["cuda", "cpu"],
    default="cuda"
)

args = parser.parse_args()

print("XGBoost版本：", xgb.__version__)
print("训练设备：", args.device)


# ==================================================
# 2. 读取训练集和验证集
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

val_amount = val["TransactionAmt"].to_numpy(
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

assert np.isin(y_train, [0, 1]).all()
assert np.isin(y_val, [0, 1]).all()
assert np.isfinite(val_amount).all()
assert (val_amount >= 0).all()

print("训练集数量：", len(train))
print("验证集数量：", len(val))


# ==================================================
# 3. 读取V9历史行为特征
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

print("E1历史行为特征：", e1_cols)


# ==================================================
# 4. 构建金额特征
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


# ==================================================
# 5. 构建原始特征矩阵
# ==================================================

X_train = train.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

X_val = val.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

assert X_train.columns.equals(X_val.columns)
assert X_train.shape[1] == 432

train_amount_features = build_amount_features(
    X_train
)

val_amount_features = build_amount_features(
    X_val
)


# ==================================================
# 6. 处理类别特征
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
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2"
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

    X_val[col] = pd.Categorical(
        X_val[col].astype("string"),
        categories=X_train[col].cat.categories
    )

print("类别特征数量：", len(categorical_cols))


# ==================================================
# 7. 构建三套特征方案
# ==================================================

# 原始432维特征
X_train_v1 = X_train
X_val_v1 = X_val

# V6-B：438维特征
X_train_v6 = pd.concat(
    [
        X_train,
        train_amount_features
    ],
    axis=1
)

X_val_v6 = pd.concat(
    [
        X_val,
        val_amount_features
    ],
    axis=1
)

# V9-A：446维特征
X_train_v9 = pd.concat(
    [
        X_train_v6,
        train_history[e1_cols]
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

assert X_train_v1.shape[1] == 432
assert X_train_v6.shape[1] == 438
assert X_train_v9.shape[1] == 446


# ==================================================
# 8. 构建E6代理实体分组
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

print("E6分组统计：")

for name, mask in groups.items():

    print(name, "：", mask.sum())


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
            tp + tn,
            len(y)
        ),

        "precision": safe_divide(
            tp,
            tp + fp
        ),

        "recall": safe_divide(
            tp,
            tp + fn
        ),

        "f1": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),

        "fpr": safe_divide(
            fp,
            fp + tn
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
# 10. 搜索最优业务阈值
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

    # Precision不低于80%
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

    # FPR不超过1%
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
# 11. 定义XGBoost实验方案
# ==================================================

experiments = {

    "XGB_A": (
        X_train_v1,
        X_val_v1,
        6
    ),

    "XGB_B": (
        X_train_v6,
        X_val_v6,
        6
    ),

    "XGB_C": (
        X_train_v9,
        X_val_v9,
        6
    ),

    "XGB_D": (
        X_train_v9,
        X_val_v9,
        8
    )
}

results = []
summary_results = []
group_results = []


# ==================================================
# 12. 定义模型训练函数
# ==================================================

def run_experiment(
    name,
    X_tr,
    X_va,
    max_depth
):

    print("=" * 70)

    print("当前实验：", name)

    print("训练集维度：", X_tr.shape)
    print("验证集维度：", X_va.shape)

    print("最大树深度：", max_depth)

    print("=" * 70)

    # --------------------------------------------------
    # 12.1 定义提前停止机制
    # --------------------------------------------------

    early_stop = xgb.callback.EarlyStopping(

        rounds=40,

        metric_name="average_precision_score",

        data_name="validation_0",

        maximize=True,

        save_best=True
    )

    # --------------------------------------------------
    # 12.2 创建XGBoost模型
    # --------------------------------------------------

    model = xgb.XGBClassifier(

        objective="binary:logistic",

        eval_metric=average_precision_score,

        disable_default_eval_metric=True,

        n_estimators=1500,

        learning_rate=0.05,

        max_depth=max_depth,

        min_child_weight=1,

        max_bin=127,

        subsample=1.0,

        colsample_bytree=1.0,

        reg_alpha=0,

        reg_lambda=1,

        scale_pos_weight=1,

        tree_method="hist",

        grow_policy="depthwise",

        device=args.device,

        enable_categorical=True,

        n_jobs=10,

        random_state=42,

        callbacks=[early_stop]
    )

    # --------------------------------------------------
    # 12.3 模型训练
    # --------------------------------------------------

    start = time.time()

    model.fit(

        X_tr,
        y_train,

        eval_set=[
            (X_va, y_val)
        ],

        verbose=100
    )

    train_seconds = time.time() - start

    # --------------------------------------------------
    # 12.4 获取预测分数
    # --------------------------------------------------

    scores = model.predict_proba(
        X_va
    )[:, 1]

    assert np.isfinite(scores).all()

    ap = average_precision_score(
        y_val,
        scores
    )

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

    # --------------------------------------------------
    # 12.5 模型基本信息
    # --------------------------------------------------

    summary = {

        "model": name,

        "feature_count": X_tr.shape[1],

        "max_depth": max_depth,

        "ap": ap,

        "roc_auc": roc_auc,

        "pr_auc": pr_auc,

        "best_iteration": (
            model.best_iteration + 1
        ),

        "train_seconds": train_seconds
    }

    prefixes = {

        "max_f1": "max_f1",

        "precision_ge_80": "p80",

        "fpr_le_1pct": "fpr1"
    }

    # --------------------------------------------------
    # 12.6 不同业务策略下的模型评价
    # --------------------------------------------------

    for strategy, threshold in thresholds.items():

        result = evaluate(

            y_val,

            scores,

            val_amount,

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

    # --------------------------------------------------
    # 12.7 冷启动及长尾分组评价
    # --------------------------------------------------

    threshold = thresholds["fpr_le_1pct"]

    for group_name, mask in groups.items():

        y_group = y_val[mask]

        score_group = scores[mask]

        amount_group = val_amount[mask]

        result = evaluate(

            y_group,

            score_group,

            amount_group,

            threshold
        )

        group_ap = np.nan
        group_auc = np.nan

        if len(np.unique(y_group)) == 2:

            group_ap = average_precision_score(
                y_group,
                score_group
            )

            group_auc = roc_auc_score(
                y_group,
                score_group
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

    # --------------------------------------------------
    # 12.8 保存模型
    # --------------------------------------------------

    model.save_model(
        str(BASE_DIR / f"{name}_model.json")
    )

    # --------------------------------------------------
    # 12.9 保存逐笔交易预测结果
    # --------------------------------------------------

    pd.DataFrame({

        "TransactionID": val_ids,

        "isFraud": y_val,

        "fraud_score": scores

    }).to_csv(

        BASE_DIR / f"{name}_predictions.csv",

        index=False
    )

    # --------------------------------------------------
    # 12.10 保存特征重要性
    # --------------------------------------------------

    gain = model.get_booster().get_score(
        importance_type="gain"
    )

    importance = pd.DataFrame({

        "feature": X_tr.columns,

        "importance": [
            gain.get(col, 0.0)
            for col in X_tr.columns
        ]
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

        BASE_DIR / f"{name}_importance.csv",

        index=False
    )

    # --------------------------------------------------
    # 12.11 保存训练历史
    # --------------------------------------------------

    history = pd.DataFrame(
        model.evals_result()["validation_0"]
    )

    history.index = history.index + 1

    history.to_csv(

        BASE_DIR / f"{name}_history.csv",

        index_label="iteration"
    )

    # --------------------------------------------------
    # 12.12 输出当前模型结果
    # --------------------------------------------------

    print("=" * 70)

    print(name, "实验结果")

    print("=" * 70)

    for key, value in summary.items():

        print(key, "：", value)

    print("\n重要性最高的20个特征：")

    print(
        importance.head(20).to_string(index=False)
    )

    # 每完成一个模型就保存实验结果
    pd.DataFrame(results).to_csv(

        BASE_DIR / "xgboost_comparison.csv",

        index=False
    )

    pd.DataFrame(summary_results).to_csv(

        BASE_DIR / "xgboost_summary.csv",

        index=False
    )

    pd.DataFrame(group_results).to_csv(

        BASE_DIR / "xgboost_group_report.csv",

        index=False
    )


# ==================================================
# 13. 训练四个XGBoost模型
# ==================================================

for name, config in experiments.items():

    X_tr, X_va, max_depth = config

    run_experiment(

        name,

        X_tr,

        X_va,

        max_depth
    )


# ==================================================
# 14. XGBoost内部模型比较
# ==================================================

xgb_summary = pd.DataFrame(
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

print("XGBoost实验结果")

print("=" * 110)

print(

    xgb_summary[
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
# 15. 与LightGBM模型进行比较
# ==================================================

lgb_summary = pd.read_csv(

    BASE_DIR / "lightgbm_v10_summary.csv"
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

    BASE_DIR / "lgb_xgb_summary.csv",

    index=False
)

print("=" * 110)

print("LightGBM与XGBoost综合模型排行榜")

print("=" * 110)

print(

    comparison[show_cols]

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 16. 冷启动与长尾模型比较
# ==================================================

lgb_groups = pd.read_csv(

    BASE_DIR / "lightgbm_v10_group_comparison.csv"
)

group_comparison = pd.concat(

    [
        lgb_groups,
        pd.DataFrame(group_results)
    ],

    ignore_index=True
)

group_comparison.to_csv(

    BASE_DIR / "lgb_xgb_group_comparison.csv",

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
# 17. 输出各指标最优模型
# ==================================================

metrics = {

    "ap": "最高AP",

    "roc_auc": "最高ROC-AUC",

    "max_f1_f1": "最高F1",

    "p80_recall": "80%精确率约束下最高Recall",

    "fpr1_recall": "1%误报约束下最高Recall",

    "fpr1_amount_recall": "对应最高金额Recall"
}

for metric, title in metrics.items():

    valid = comparison.dropna(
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

print("XGBoost全部实验完成")

print("新增模型数量：", len(xgb_summary))

print("参与综合比较模型数量：", len(comparison))

print("复用之前的金额与历史行为特征")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验结果已保存")

print("=" * 60)