import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier, Pool

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    auc
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 1. 设置训练设备
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--device",
    choices=["GPU", "CPU"],
    default="GPU"
)

args = parser.parse_args()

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

assert train["TransactionID"].is_unique
assert val["TransactionID"].is_unique

assert not train["TransactionID"].isin(
    val["TransactionID"]
).any()

assert (
    train["TransactionDT"].max()
    < val["TransactionDT"].min()
)

# 训练集按照时间顺序排列
train = train.sort_values(
    ["TransactionDT", "TransactionID"]
).reset_index(drop=True)

val = val.reset_index(drop=True)

train_ids = train["TransactionID"].to_numpy()
val_ids = val["TransactionID"].to_numpy()

y_train = train["isFraud"].to_numpy(dtype="int8")
y_val = val["isFraud"].to_numpy(dtype="int8")

val_amount = val["TransactionAmt"].to_numpy(
    dtype="float64"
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

    history = history.set_index("TransactionID")

    assert history.index.is_unique
    assert len(history) == len(ids)

    assert history.index.difference(
        pd.Index(ids)
    ).empty

    history = history.loc[ids]

    cols = [
        col for col in history.columns
        if col.startswith("E1_")
    ]

    assert len(cols) == 8

    return history[cols].reset_index(drop=True)


train_history = load_history(
    "v9_train_history_features.parquet",
    train_ids
)

val_history = load_history(
    "v9_val_history_features.parquet",
    val_ids
)

assert train_history.columns.equals(
    val_history.columns
)


# ==================================================
# 4. 构建金额特征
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
# 6. 处理CatBoost类别特征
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


# CatBoost类别特征不能直接包含NaN或浮点类别
# V:表示真实类别，M:表示缺失类别
def encode_category(series):

    values = series.astype("string")

    return (
        ("V:" + values)
        .fillna("M:")
        .astype(object)
    )


for col in categorical_cols:

    X_train[col] = encode_category(
        X_train[col]
    )

    X_val[col] = encode_category(
        X_val[col]
    )

print("类别特征数量：", len(categorical_cols))
print("类别特征：", categorical_cols)


# ==================================================
# 7. 构建三套特征方案
# ==================================================

X_train_v1 = X_train
X_val_v1 = X_val

X_train_v6 = pd.concat(
    [X_train, train_amount_features],
    axis=1
)

X_val_v6 = pd.concat(
    [X_val, val_amount_features],
    axis=1
)

X_train_v9 = pd.concat(
    [X_train_v6, train_history],
    axis=1
)

X_val_v9 = pd.concat(
    [X_val_v6, val_history],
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
        valid & (support >= 1) & (support <= 4)
    ),

    "medium": (
        valid & (support >= 5) & (support <= 19)
    ),

    "head": valid & (support >= 20),

    "missing": ~valid
}

assert sum(
    mask.sum() for mask in groups.values()
) == len(val)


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
# 10. 搜索业务决策阈值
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
# 11. 定义CatBoost实验方案
# ==================================================

experiments = {

    "CAT_A": (
        X_train_v1,
        X_val_v1,
        6
    ),

    "CAT_B": (
        X_train_v6,
        X_val_v6,
        6
    ),

    "CAT_C": (
        X_train_v9,
        X_val_v9,
        6
    ),

    "CAT_D": (
        X_train_v9,
        X_val_v9,
        8
    )
}

results = []
summary_results = []
group_results = []
check_results = []


# ==================================================
# 12. 定义模型训练函数
# ==================================================

def run_experiment(name, X_tr, X_va, depth):

    print("=" * 70)
    print("当前实验：", name)
    print("训练集维度：", X_tr.shape)
    print("验证集维度：", X_va.shape)
    print("最大树深度：", depth)
    print("=" * 70)

    # ----------------------------------------------
    # 12.1 构建CatBoost数据容器
    # ----------------------------------------------

    train_pool = Pool(

        data=X_tr,

        label=y_train,

        cat_features=categorical_cols,

        thread_count=10
    )

    val_pool = Pool(

        data=X_va,

        label=y_val,

        cat_features=categorical_cols,

        thread_count=10
    )

    # ----------------------------------------------
    # 12.2 设置模型参数
    # ----------------------------------------------

    params = {

        "iterations": 1500,

        "learning_rate": 0.05,

        "depth": depth,

        "loss_function": "Logloss",

        "eval_metric": "Logloss",

        "l2_leaf_reg": 3,

        "border_count": 127,

        "boosting_type": "Plain",

        "grow_policy": "SymmetricTree",

        "max_ctr_complexity": 1,

        "counter_calc_method": "SkipTest",

        "has_time": True,

        "random_seed": 42,

        "thread_count": 10,

        "task_type": args.device,

        "allow_writing_files": False,

        "verbose": 100
    }

    if args.device == "GPU":

        params["devices"] = "0"

    model = CatBoostClassifier(**params)

    # ----------------------------------------------
    # 12.3 训练模型
    # ----------------------------------------------

    start = time.time()

    # 训练阶段不传入验证集
    # 避免类别统计依赖验证集数据

    model.fit(
        train_pool,
        use_best_model=False
    )

    train_seconds = time.time() - start

    # ----------------------------------------------
    # 12.4 分阶段搜索最佳AP
    # ----------------------------------------------

    print("开始搜索最佳树数量")

    best_ap = -np.inf
    best_tree_count = 0
    best_scores = None

    ap_history = []

    tree_count = model.tree_count_

    step = 50

    checkpoint_counts = list(
        range(step, tree_count + 1, step)
    )

    if (
        not checkpoint_counts
        or checkpoint_counts[-1] != tree_count
    ):

        checkpoint_counts.append(tree_count)

    for n_trees, proba in zip(

        checkpoint_counts,

        model.staged_predict_proba(

            val_pool,

            eval_period=step,

            thread_count=10
        ),

        strict=True
    ):

        scores = proba[:, 1]

        ap = average_precision_score(
            y_val,
            scores
        )

        ap_history.append({

            "iteration": n_trees,

            "ap": ap
        })

        print(
            "树数量：", n_trees,
            "验证集AP：", round(ap, 6)
        )

        if ap > best_ap:

            best_ap = ap

            best_tree_count = n_trees

            best_scores = scores.copy()

    assert best_tree_count > 0
    assert best_scores is not None

    print("最佳AP：", best_ap)
    print("最佳树数量：", best_tree_count)

    # ----------------------------------------------
    # 12.5 保留最佳树数量
    # ----------------------------------------------

    model.shrink(
        ntree_end=best_tree_count
    )

    assert model.tree_count_ == best_tree_count

    model_path = (
        BASE_DIR / f"{name}_model.cbm"
    )

    model.save_model(
        str(model_path)
    )

    # ----------------------------------------------
    # 12.6 重新加载模型并检查预测一致性
    # ----------------------------------------------

    loaded_model = CatBoostClassifier()

    loaded_model.load_model(
        str(model_path)
    )

    scores = loaded_model.predict_proba(

        val_pool,

        task_type="CPU",

        thread_count=10
    )[:, 1]

    assert loaded_model.tree_count_ == best_tree_count

    assert np.isfinite(scores).all()

    assert (
        (scores >= 0) & (scores <= 1)
    ).all()

    ap = average_precision_score(
        y_val,
        scores
    )

    ap_gap = abs(ap - best_ap)

    score_gap = np.max(
        np.abs(scores - best_scores)
    )

    print("阶段最佳AP：", best_ap)
    print("重新加载后AP：", ap)
    print("AP绝对误差：", ap_gap)
    print("最大预测分数误差：", score_gap)

    if ap_gap >= 1e-5 or score_gap >= 1e-6:

        raise RuntimeError(
            f"{name}预测一致性检查失败"
        )

    print("预测一致性检查：通过")

    check_results.append({

        "model": name,

        "checkpoint_ap": best_ap,

        "reloaded_ap": ap,

        "ap_gap": ap_gap,

        "max_score_gap": score_gap
    })

    # ----------------------------------------------
    # 12.7 计算模型排序指标
    # ----------------------------------------------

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

        "feature_count": X_tr.shape[1],

        "depth": depth,

        "ap": ap,

        "roc_auc": roc_auc,

        "pr_auc": pr_auc,

        "best_iteration": best_tree_count,

        "train_seconds": train_seconds,

        "p80_recall": np.nan
    }

    prefixes = {

        "max_f1": "max_f1",

        "precision_ge_80": "p80",

        "fpr_le_1pct": "fpr1"
    }

    # ----------------------------------------------
    # 12.8 计算业务评价指标
    # ----------------------------------------------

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

    # ----------------------------------------------
    # 12.9 冷启动和长尾分组评价
    # ----------------------------------------------

    threshold = thresholds["fpr_le_1pct"]

    for group_name, mask in groups.items():

        y_group = y_val[mask]

        group_scores = scores[mask]

        result = evaluate(

            y_group,

            group_scores,

            val_amount[mask],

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
    # 12.10 保存预测结果
    # ----------------------------------------------

    pd.DataFrame({

        "TransactionID": val_ids,

        "isFraud": y_val,

        "fraud_score": scores

    }).to_csv(

        BASE_DIR / f"{name}_predictions.csv",

        index=False
    )

    # ----------------------------------------------
    # 12.11 保存特征重要性
    # ----------------------------------------------

    importance = pd.DataFrame({

        "feature": X_tr.columns,

        "importance": (
            loaded_model.get_feature_importance(
                type="PredictionValuesChange"
            )
        )
    })

    importance = (

        importance.sort_values(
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

    # ----------------------------------------------
    # 12.12 保存训练过程
    # ----------------------------------------------

    pd.DataFrame(ap_history).to_csv(

        BASE_DIR / f"{name}_history.csv",

        index=False
    )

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
        BASE_DIR / "catboost_comparison.csv",
        index=False
    )

    pd.DataFrame(summary_results).to_csv(
        BASE_DIR / "catboost_summary.csv",
        index=False
    )

    pd.DataFrame(group_results).to_csv(
        BASE_DIR / "catboost_group_report.csv",
        index=False
    )

    pd.DataFrame(check_results).to_csv(
        BASE_DIR / "catboost_prediction_check.csv",
        index=False
    )


# ==================================================
# 13. 训练四个CatBoost模型
# ==================================================

for name, config in experiments.items():

    X_tr, X_va, depth = config

    run_experiment(

        name,

        X_tr,

        X_va,

        depth
    )


# ==================================================
# 14. CatBoost内部模型比较
# ==================================================

cat_summary = pd.DataFrame(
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
print("CatBoost实验结果")
print("=" * 110)

print(

    cat_summary[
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
# 15. 三种传统算法综合比较
# ==================================================

# 注意：必须读取修正后的XGBoost结果

previous_summary = pd.read_csv(

    BASE_DIR /
    "lgb_xgb_summary_corrected.csv"
)

comparison = pd.concat(

    [
        previous_summary,
        cat_summary
    ],

    ignore_index=True
)

assert comparison["model"].is_unique

comparison = comparison.sort_values(

    ["fpr1_recall", "ap"],

    ascending=False
)

comparison.to_csv(

    BASE_DIR / "traditional_models_summary.csv",

    index=False
)

print("=" * 110)

print("三种传统机器学习算法综合排行榜")

print("=" * 110)

print(

    comparison[show_cols]

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 16. 冷启动与长尾模型比较
# ==================================================

previous_groups = pd.read_csv(

    BASE_DIR /
    "lgb_xgb_group_comparison_corrected.csv"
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
    "traditional_models_group_comparison.csv",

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
# 17. 输出各项指标最高模型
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

    valid_models = comparison.dropna(
        subset=[metric]
    )

    if valid_models.empty:

        continue

    best = valid_models.loc[
        valid_models[metric].idxmax()
    ]

    print("=" * 60)

    print(title)

    print("模型：", best["model"])

    print("指标：", best[metric])


# ==================================================
# 18. 实验完成
# ==================================================

print("=" * 60)

print("CatBoost全部实验完成")

print("新增模型数量：", len(cat_summary))

print("参与综合比较模型数量：", len(comparison))

print("全部CatBoost模型通过预测一致性检查")

print("使用修正后的XGBoost预测评价结果")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验结果已保存")

print("=" * 60)