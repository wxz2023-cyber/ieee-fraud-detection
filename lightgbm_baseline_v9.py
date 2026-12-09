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
# 1. 定义代理实体方案
# ==================================================

ENTITY_SCHEMES = {
    "E1": ["card1"],

    "E4": ["card1", "addr1"],

    "E6": [
        "card1",
        "card2",
        "addr1",
        "P_emaildomain"
    ]
}


# ==================================================
# 2. 读取训练集与验证集
# ==================================================

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet"
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet"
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

n_train = len(train)

train_ids = train["TransactionID"].to_numpy()
val_ids = val["TransactionID"].to_numpy()

y_train = train["isFraud"].to_numpy(
    dtype="int8"
)

y_val = val["isFraud"].to_numpy(
    dtype="int8"
)

val_amount_raw = val[
    "TransactionAmt"
].to_numpy(dtype="float64")

print("训练集数量：", len(train))
print("验证集数量：", len(val))


# ==================================================
# 3. 拼接历史行为所需字段
# ==================================================

history_columns = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "card1",
    "card2",
    "addr1",
    "P_emaildomain"
]

# 这里只拼接交易属性
# 不拼接欺诈标签
history_data = pd.concat(
    [
        train[history_columns],
        val[history_columns]
    ],
    ignore_index=True
)

assert history_data[
    "TransactionDT"
].notna().all()

assert np.isfinite(
    history_data["TransactionAmt"]
).all()

assert (
    history_data["TransactionAmt"] >= 0
).all()

print("历史行为数据维度：", history_data.shape)


# ==================================================
# 4. 构建代理实体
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

        part = (
            value.str.len().astype("string")
            + ":"
            + value
        )

        entity = entity + "|" + part

    valid = data[columns].notna().all(axis=1)

    return entity.where(valid, pd.NA)


# ==================================================
# 5. 构建动态历史行为特征
# ==================================================

def build_history_features(data, entity, prefix):

    feature_names = [
        "entity_valid",
        "hist_count",
        "last_gap",
        "count_1h",
        "count_24h",
        "amt_mean",
        "amt_std",
        "amt_ratio"
    ]

    times = data["TransactionDT"].to_numpy(
        dtype="int64"
    )

    amounts = data["TransactionAmt"].to_numpy(
        dtype="float64"
    )

    # 初始化历史特征矩阵
    output = np.full(
        (len(data), len(feature_names)),
        np.nan,
        dtype="float64"
    )

    # 是否存在有效代理实体
    output[:, 0] = entity.notna().to_numpy()

    # 根据代理实体获取交易行的位置
    groups = data.groupby(
        entity,
        sort=False,
        dropna=True
    ).indices

    for positions in groups.values():

        positions = np.asarray(
            positions,
            dtype="int64"
        )

        # ------------------------------------------
        # 5.1 按交易时间排序
        # ------------------------------------------

        order = np.argsort(
            times[positions],
            kind="stable"
        )

        positions = positions[order]

        t = times[positions]

        a = amounts[positions]

        # ------------------------------------------
        # 5.2 查找严格早于当前时间的交易
        # ------------------------------------------

        left = np.searchsorted(
            t,
            t,
            side="left"
        )

        count = left

        output[positions, 1] = count

        # ------------------------------------------
        # 5.3 距离上一次交易的时间
        # ------------------------------------------

        gap = np.full(
            len(t),
            np.nan
        )

        has_history = count > 0

        gap[has_history] = (
            t[has_history]
            - t[left[has_history] - 1]
        )

        output[positions, 2] = gap

        # ------------------------------------------
        # 5.4 过去1小时交易次数
        # ------------------------------------------

        start_1h = np.searchsorted(
            t,
            t - 3600,
            side="left"
        )

        count_1h = left - start_1h

        output[positions, 3] = count_1h

        # ------------------------------------------
        # 5.5 过去24小时交易次数
        # ------------------------------------------

        start_24h = np.searchsorted(
            t,
            t - 86400,
            side="left"
        )

        count_24h = left - start_24h

        output[positions, 4] = count_24h

        # ------------------------------------------
        # 5.6 历史金额累计和
        # ------------------------------------------

        prefix_sum = np.r_[
            0.0,
            np.cumsum(a, dtype="float64")
        ]

        prefix_square_sum = np.r_[
            0.0,
            np.cumsum(a * a, dtype="float64")
        ]

        history_sum = prefix_sum[left]

        history_square_sum = (
            prefix_square_sum[left]
        )

        # ------------------------------------------
        # 5.7 历史平均金额
        # ------------------------------------------

        mean = np.divide(
            history_sum,
            count,
            out=np.full(len(t), np.nan),
            where=count > 0
        )

        output[positions, 5] = mean

        # ------------------------------------------
        # 5.8 历史金额标准差
        # ------------------------------------------

        square_mean = np.divide(
            history_square_sum,
            count,
            out=np.full(len(t), np.nan),
            where=count > 0
        )

        variance = square_mean - mean ** 2

        variance = np.maximum(
            variance,
            0
        )

        std = np.sqrt(variance)

        # 历史不足2笔时暂不计算波动程度
        std[count < 2] = np.nan

        output[positions, 6] = std

        # ------------------------------------------
        # 5.9 当前金额 / 历史平均金额
        # ------------------------------------------

        ratio = np.divide(
            a,
            mean,
            out=np.full(len(t), np.nan),
            where=mean > 0
        )

        output[positions, 7] = ratio

    columns = [
        f"{prefix}_{name}"
        for name in feature_names
    ]

    features = pd.DataFrame(
        output,
        columns=columns,
        index=data.index
    )

    return features


# ==================================================
# 6. 小样本验证：防止时间泄漏
# ==================================================

toy = pd.DataFrame({
    "card1": [1, 1, 1, 1, 2],

    "TransactionDT": [
        100, 200, 200, 300, 400
    ],

    "TransactionAmt": [
        10, 20, 30, 40, 50
    ]
})

toy_entity = build_entity(
    toy,
    ["card1"]
)

toy_features = build_history_features(
    toy,
    toy_entity,
    "E1"
)

expected_counts = [
    0, 1, 1, 3, 0
]

assert np.array_equal(
    toy_features[
        "E1_hist_count"
    ].to_numpy(),
    expected_counts
)

# 两笔同一时间发生的交易
# 都只能使用时间100的交易
assert toy_features.loc[
    1, "E1_amt_mean"
] == 10

assert toy_features.loc[
    2, "E1_amt_mean"
] == 10

print("=" * 60)
print("时间泄漏小样本检查通过")
print("=" * 60)

print(
    pd.concat(
        [toy, toy_features],
        axis=1
    ).to_string(index=False)
)


# ==================================================
# 7. 构建三个粒度的历史特征
# ==================================================

all_history_features = {}

e6_support = None
e6_valid = None

for name, columns in ENTITY_SCHEMES.items():

    print("=" * 60)
    print("构建历史特征：", name)
    print("实体字段：", columns)
    print("=" * 60)

    start = time.time()

    entity = build_entity(
        history_data,
        columns
    )

    features = build_history_features(
        history_data,
        entity,
        name
    )

    all_history_features[name] = features

    print("新增特征维度：", features.shape)

    print(
        "构建耗时：",
        round(time.time() - start, 2),
        "秒"
    )

    print(
        features.head(10)
        .round(4)
        .to_string(index=False)
    )

    # 保存E6固定训练集支持度
    # 用于与V9.2保持相同分组口径
    if name == "E6":

        train_entity = entity.iloc[:n_train]

        val_entity = entity.iloc[n_train:]

        train_counts = train_entity.value_counts()

        e6_support = (
            val_entity.map(train_counts)
            .fillna(0)
            .to_numpy(dtype="int64")
        )

        e6_valid = val_entity.notna().to_numpy()


# ==================================================
# 8. 保存历史行为特征
# ==================================================

history_features = pd.concat(
    list(all_history_features.values()),
    axis=1
)

assert history_features.shape[1] == 24

train_history = (
    history_features
    .iloc[:n_train]
    .reset_index(drop=True)
)

val_history = (
    history_features
    .iloc[n_train:]
    .reset_index(drop=True)
)

train_history.assign(
    TransactionID=train_ids
).to_parquet(
    BASE_DIR / "v9_train_history_features.parquet",
    index=False
)

val_history.assign(
    TransactionID=val_ids
).to_parquet(
    BASE_DIR / "v9_val_history_features.parquet",
    index=False
)

print("历史特征已保存")


# ==================================================
# 9. 保留V6-B金额特征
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
# 10. 处理原始特征
# ==================================================

X_train = train.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

X_val = val.drop(
    columns=["TransactionID", "isFraud"]
).reset_index(drop=True)

assert X_train.columns.equals(
    X_val.columns
)

assert X_train.shape[1] == 432

train_amount = build_amount_features(
    X_train
)

val_amount = build_amount_features(
    X_val
)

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

    X_train[col] = X_train[col].astype(
        "category"
    )

    X_val[col] = pd.Categorical(
        X_val[col],
        categories=X_train[col].cat.categories
    )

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
# 11. 定义统一评价函数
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
# 12. 搜索业务阈值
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

    tp = np.cumsum(
        sorted_y == 1
    )[last]

    fp = np.cumsum(
        sorted_y == 0
    )[last]

    total_positive = np.sum(y == 1)
    total_negative = np.sum(y == 0)

    fn = total_positive - tp

    report = pd.DataFrame({

        "threshold": sorted_scores[last],

        "precision": tp / (tp + fp),

        "recall": tp / total_positive,

        "f1": 2 * tp / (
            2 * tp + fp + fn
        ),

        "fpr": fp / total_negative
    })

    strategies = {
        "default": 0.5
    }

    best = report.sort_values(
        ["f1", "precision", "threshold"],
        ascending=False
    ).iloc[0]

    strategies["max_f1"] = float(
        best["threshold"]
    )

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
# 13. 定义实验方案
# ==================================================

experiments = {
    "V9_A": ["E1"],

    "V9_B": ["E4"],

    "V9_C": ["E6"],

    "V9_D": ["E1", "E4", "E6"]
}

results = []

summary_results = []

group_results = []

# 固定训练集历史支持度分组
e6_groups = {

    "cold_start": (
        e6_valid & (e6_support == 0)
    ),

    "long_tail": (
        e6_valid
        & (e6_support >= 1)
        & (e6_support <= 4)
    ),

    "medium": (
        e6_valid
        & (e6_support >= 5)
        & (e6_support <= 19)
    ),

    "head": (
        e6_valid & (e6_support >= 20)
    ),

    "missing": ~e6_valid
}


# ==================================================
# 14. 模型训练函数
# ==================================================

def run_experiment(name, entities):

    print("=" * 60)
    print("当前实验：", name)
    print("=" * 60)

    new_cols = [
        col
        for col in history_features.columns

        if any(
            col.startswith(e + "_")
            for e in entities
        )
    ]

    X_train_new = pd.concat(
        [
            X_train_base,
            train_history[new_cols]
        ],
        axis=1
    )

    X_val_new = pd.concat(
        [
            X_val_base,
            val_history[new_cols]
        ],
        axis=1
    )

    print("新增特征数量：", len(new_cols))

    print(
        "总特征数量：",
        X_train_new.shape[1]
    )

    # ----------------------------------------------
    # 14.1 创建模型
    # ----------------------------------------------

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

    # ----------------------------------------------
    # 14.2 训练模型
    # ----------------------------------------------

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

    # ----------------------------------------------
    # 14.3 获取预测结果
    # ----------------------------------------------

    scores = model.predict_proba(
        X_val_new,
        num_iteration=model.best_iteration_
    )[:, 1]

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

    summary = {
        "model": name,

        "feature_count": X_train_new.shape[1],

        "ap": ap,

        "roc_auc": roc_auc,

        "pr_auc": pr_auc,

        "train_seconds": train_seconds,

        "best_iteration": model.best_iteration_
    }

    # ----------------------------------------------
    # 14.4 评价不同业务策略
    # ----------------------------------------------

    prefixes = {
        "max_f1": "max_f1",

        "precision_ge_80": "p80",

        "fpr_le_1pct": "fpr1"
    }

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
                "amount_recall",
                "threshold"
            ]:

                summary[
                    f"{prefix}_{metric}"
                ] = result[metric]

    summary_results.append(summary)

    # ----------------------------------------------
    # 14.5 E6冷启动与长尾分组评价
    # ----------------------------------------------

    threshold = thresholds["fpr_le_1pct"]

    for group_name, mask in e6_groups.items():

        y_group = y_val[mask]

        score_group = scores[mask]

        amount_group = val_amount_raw[mask]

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

            "fraud_count": int(
                y_group.sum()
            ),

            "ap": group_ap,

            "roc_auc": group_auc
        })

        group_results.append(result)

    # ----------------------------------------------
    # 14.6 特征重要性
    # ----------------------------------------------

    importance = pd.DataFrame({

        "feature": X_train_new.columns,

        "importance": (
            model.booster_.feature_importance(
                importance_type="gain"
            )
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

    print("新增历史特征重要性：")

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

    # ----------------------------------------------
    # 14.7 保存模型
    # ----------------------------------------------

    model.booster_.save_model(
        str(
            BASE_DIR /
            f"lightgbm_{name}_model.txt"
        ),
        num_iteration=model.best_iteration_
    )

    # ----------------------------------------------
    # 14.8 保存逐笔交易预测结果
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

    history = pd.DataFrame(
        model.evals_result_["valid_0"]
    )

    history.index = history.index + 1

    history.to_csv(
        BASE_DIR /
        f"lightgbm_{name}_history.csv",

        index_label="iteration"
    )

    print("=" * 60)
    print(name, "实验结果")
    print("=" * 60)

    for key, value in summary.items():

        print(key, "：", value)


# ==================================================
# 15. 运行四种实验
# ==================================================

for name, entities in experiments.items():

    run_experiment(
        name,
        entities
    )


# ==================================================
# 16. 保存V9完整实验结果
# ==================================================

comparison = pd.DataFrame(results)

comparison.to_csv(

    BASE_DIR /
    "lightgbm_v9_comparison.csv",

    index=False
)

v9_summary = pd.DataFrame(
    summary_results
)


# ==================================================
# 17. 与之前的11个模型比较
# ==================================================

previous_summary = pd.read_csv(
    BASE_DIR / "fraud_model_summary.csv"
)

summary = pd.concat(
    [
        previous_summary,
        v9_summary
    ],
    ignore_index=True
)

summary = summary.sort_values(
    ["fpr1_recall", "ap"],
    ascending=False
)

summary.to_csv(
    BASE_DIR /
    "lightgbm_v9_summary.csv",

    index=False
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

print("=" * 100)
print("全部模型综合评价排行榜")
print("=" * 100)

print(
    summary[show_cols]
    .round(6)
    .to_string(index=False)
)


# ==================================================
# 18. E6冷启动与长尾模型对比
# ==================================================

previous_groups = pd.read_csv(
    BASE_DIR /
    "proxy_entity_model_report.csv"
)

previous_groups = previous_groups[
    (previous_groups["scheme"] == "E6")
    & (
        previous_groups["model"].isin([
            "V1",
            "V6_B",
            "V7_B",
            "V8_A",
            "V8_B"
        ])
    )
]

group_comparison = pd.concat(
    [
        previous_groups,
        pd.DataFrame(group_results)
    ],
    ignore_index=True
)

group_comparison.to_csv(

    BASE_DIR /
    "lightgbm_v9_group_comparison.csv",

    index=False
)

for group_name in [
    "cold_start",
    "long_tail",
    "medium",
    "head",
    "missing"
]:

    print("=" * 100)

    print(
        "E6分组模型对比：",
        group_name
    )

    print("=" * 100)

    subset = group_comparison[
        group_comparison["group"] == group_name
    ]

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
# 19. 输出各项指标最高模型
# ==================================================

metrics = {
    "ap": "最高AP",

    "roc_auc": "最高ROC-AUC",

    "max_f1_f1": "最高F1",

    "p80_recall": "80%精确率约束下最高Recall",

    "fpr1_recall": "1%误报约束下最高Recall",

    "fpr1_amount_recall": "1%误报召回策略下最高金额Recall"
}

for metric, title in metrics.items():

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
# 20. 实验完成
# ==================================================

print("=" * 60)

print("V9.3 历史行为特征工程全部完成")

print("新增历史特征数量：24")

print("训练模型数量：4")

print("历史特征未使用欺诈标签")

print("仅使用严格早于当前交易的信息")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验结果已保存")

print("=" * 60)