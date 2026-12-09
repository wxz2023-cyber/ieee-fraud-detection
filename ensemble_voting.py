from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 1. 读取上一阶段的预测矩阵
# ==================================================

data = pd.read_parquet(
    BASE_DIR / "ensemble_val_scores.parquet"
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet",
    columns=[
        "TransactionID",
        "TransactionDT",
        "isFraud"
    ]
).set_index("TransactionID")

assert data.index.is_unique
assert val.index.is_unique
assert len(data) == len(val)
assert data.index.difference(val.index).empty

val = val.loc[data.index]

assert np.array_equal(
    data["isFraud"].to_numpy(),
    val["isFraud"].to_numpy()
)

data["TransactionDT"] = val["TransactionDT"]

data = data.sort_values(
    "TransactionDT",
    kind="stable"
)

MODEL_NAMES = [
    "LGB",
    "XGB_C",
    "XGB_D",
    "CAT_C",
    "CAT_D"
]

P = data[MODEL_NAMES].to_numpy(
    dtype="float64"
)

y = data["isFraud"].to_numpy(
    dtype="int8"
)

amount = data["TransactionAmt"].to_numpy(
    dtype="float64"
)

times = data["TransactionDT"].to_numpy()

assert np.isfinite(P).all()
assert ((P >= 0) & (P <= 1)).all()
assert np.isin(y, [0, 1]).all()
assert np.isfinite(amount).all()
assert (amount >= 0).all()

print("预测矩阵维度：", P.shape)
print("欺诈交易数量：", y.sum())


# ==================================================
# 2. 按照时间划分融合开发集与评价集
# ==================================================

cut_time = times[len(times) // 2]

# 同一时间戳的交易放入同一个集合
fit_mask = times < cut_time
check_mask = times >= cut_time

assert times[fit_mask].max() < times[check_mask].min()

assert len(np.unique(y[fit_mask])) == 2
assert len(np.unique(y[check_mask])) == 2

print("=" * 60)

print("融合开发集数量：", fit_mask.sum())

print("融合评价集数量：", check_mask.sum())

print("开发集欺诈数量：", y[fit_mask].sum())

print("评价集欺诈数量：", y[check_mask].sum())

print("=" * 60)


# ==================================================
# 3. 定义安全除法
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


# ==================================================
# 4. 定义统一评价函数
# ==================================================

def evaluate(y_true, scores, amt, threshold):

    pred = scores >= threshold

    tp = int(np.sum(
        (y_true == 1) & pred
    ))

    fp = int(np.sum(
        (y_true == 0) & pred
    ))

    fn = int(np.sum(
        (y_true == 1) & ~pred
    ))

    tn = int(np.sum(
        (y_true == 0) & ~pred
    ))

    ap = np.nan
    roc_auc = np.nan

    if len(np.unique(y_true)) == 2:

        ap = average_precision_score(
            y_true, scores
        )

        roc_auc = roc_auc_score(
            y_true, scores
        )

    return {
        "threshold": threshold,

        "accuracy": safe_divide(
            tp + tn, len(y_true)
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
            amt[(y_true == 1) & pred].sum(),
            amt[y_true == 1].sum()
        ),

        "ap": ap,

        "roc_auc": roc_auc,

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "tn": tn
    }


# ==================================================
# 5. 搜索不同业务策略的最佳阈值
# ==================================================

def find_thresholds(y_true, scores):

    order = np.argsort(
        -scores,
        kind="stable"
    )

    sorted_y = y_true[order]
    sorted_scores = scores[order]

    # 相同风险分数必须同时划入同一类
    last = np.r_[
        sorted_scores[:-1] != sorted_scores[1:],
        True
    ]

    tp = np.cumsum(sorted_y == 1)[last]
    fp = np.cumsum(sorted_y == 0)[last]

    positive = np.sum(y_true == 1)
    negative = np.sum(y_true == 0)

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

    thresholds = {
        "default": 0.5
    }

    # 最大F1策略
    best = report.sort_values(
        ["f1", "precision", "threshold"],
        ascending=False
    ).iloc[0]

    thresholds["max_f1"] = float(
        best["threshold"]
    )

    # Precision不低于80%
    candidates = report[
        report["precision"] >= 0.8
    ]

    if not candidates.empty:

        best = candidates.sort_values(
            ["recall", "precision", "threshold"],
            ascending=False
        ).iloc[0]

        thresholds["p80"] = float(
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

        thresholds["fpr1"] = float(
            best["threshold"]
        )

    else:

        thresholds["fpr1"] = np.inf

    return thresholds


# ==================================================
# 6. 构建Rank Voting风险排名矩阵
# ==================================================

def build_rank_matrix(P, reference_mask):

    rank_matrix = np.empty_like(
        P,
        dtype="float64"
    )

    for j in range(P.shape[1]):

        # 只用较早的融合开发集建立参考分布
        reference = np.sort(
            P[reference_mask, j]
        )

        left = np.searchsorted(
            reference,
            P[:, j],
            side="left"
        )

        right = np.searchsorted(
            reference,
            P[:, j],
            side="right"
        )

        # 使用平均排名处理相同分数
        rank_matrix[:, j] = (
            (left + right)
            / (2 * len(reference))
        )

    return rank_matrix


R = build_rank_matrix(
    P,
    fit_mask
)

assert R.shape == P.shape

assert ((R >= 0) & (R <= 1)).all()

print("风险排名矩阵构建完成")

print(
    pd.DataFrame(
        R[:5],
        columns=MODEL_NAMES
    )
)


# ==================================================
# 7. 创建候选权重组合
# ==================================================

weight_candidates = {}


def add_weights(weights):

    w = np.asarray(
        weights,
        dtype="float64"
    )

    assert len(w) == len(MODEL_NAMES)

    assert np.isclose(
        w.sum(), 1.0
    )

    assert (w >= 0).all()

    key = tuple(
        np.round(w, 8)
    )

    weight_candidates[key] = w


# --------------------------------------------------
# 7.1 LightGBM与其他模型两两融合
# --------------------------------------------------

for other in range(1, 5):

    for i in range(1, 10):

        w = np.zeros(5)

        w[0] = i / 10

        w[other] = 1 - w[0]

        add_weights(w)


# --------------------------------------------------
# 7.2 三种算法联合融合
# --------------------------------------------------

for xgb_index in [1, 2]:

    for cat_index in [3, 4]:

        for i in range(1, 4):

            for j in range(1, 5 - i):

                k = 5 - i - j

                if k <= 0:
                    continue

                w = np.zeros(5)

                w[0] = i / 5

                w[xgb_index] = j / 5

                w[cat_index] = k / 5

                add_weights(w)


# --------------------------------------------------
# 7.3 三种算法等权融合
# --------------------------------------------------

for xgb_index in [1, 2]:

    for cat_index in [3, 4]:

        w = np.zeros(5)

        w[0] = 1 / 3

        w[xgb_index] = 1 / 3

        w[cat_index] = 1 / 3

        add_weights(w)


print("候选权重组合数量：", len(weight_candidates))


# ==================================================
# 8. 定义融合函数
# ==================================================

def blend(matrix, weights):

    # 每笔交易的五个模型分数加权求和
    return matrix @ weights


# ==================================================
# 9. 在融合开发集搜索最佳权重
# ==================================================

search_results = []

best_models = {}

for method, matrix in {

    "soft": P,

    "rank": R

}.items():

    print("=" * 60)

    print("当前融合方法：", method)

    print("=" * 60)

    best_key = None

    for number, w in enumerate(
        weight_candidates.values(), start=1
    ):

        scores = blend(
            matrix[fit_mask],
            w
        )

        thresholds = find_thresholds(
            y[fit_mask],
            scores
        )

        result = evaluate(

            y[fit_mask],

            scores,

            amount[fit_mask],

            thresholds["fpr1"]
        )

        result.update({
            "method": method,

            "candidate": number
        })

        for model_name, weight in zip(
            MODEL_NAMES, w
        ):

            result[
                f"weight_{model_name}"
            ] = weight

        search_results.append(result)

        # 优先选择1%误报约束下召回率最高的方案
        # Recall相同，再比较AP及金额召回率
        key = (

            result["recall"],

            result["ap"],

            result["amount_recall"]
        )

        if best_key is None or key > best_key:

            best_key = key

            best_models[method] = w.copy()

        if number % 10 == 0:

            print(
                "已完成候选方案：",
                number
            )

    print("当前最佳权重：")

    print(
        dict(
            zip(
                MODEL_NAMES,
                best_models[method]
            )
        )
    )

search_report = pd.DataFrame(
    search_results
)

search_report.to_csv(

    BASE_DIR / "voting_weight_search.csv",

    index=False
)


# ==================================================
# 10. 确定最终需要比较的模型
# ==================================================

selected = {}

# 保留五个单模型作为对照
for i, name in enumerate(MODEL_NAMES):

    w = np.zeros(5)

    w[i] = 1

    selected[name] = (
        "soft",
        w
    )

# LightGBM + CatBoost-D等权融合
selected["SOFT_EQUAL_2"] = (

    "soft",

    np.array([0.5, 0, 0, 0, 0.5])
)

selected["RANK_EQUAL_2"] = (

    "rank",

    np.array([0.5, 0, 0, 0, 0.5])
)

# 三种算法等权融合
equal_three = np.array([
    1 / 3,
    0,
    1 / 3,
    0,
    1 / 3
])

selected["SOFT_EQUAL_3"] = (
    "soft",
    equal_three
)

selected["RANK_EQUAL_3"] = (
    "rank",
    equal_three
)

# 开发集搜索得到的两个最佳融合模型
selected["SOFT_BEST"] = (

    "soft",

    best_models["soft"]
)

selected["RANK_BEST"] = (

    "rank",

    best_models["rank"]
)


# ==================================================
# 11. 初始化评价报告
# ==================================================

full_results = []

check_results = []

group_results = []

weight_results = []

prediction_data = data[[
    "isFraud",
    "TransactionAmt",
    "TransactionDT",
    "E6_train_support",
    "E6_valid"
]].copy()

prediction_data["fusion_split"] = np.where(
    fit_mask,
    "development",
    "check"
)


# ==================================================
# 12. 构建E6冷启动及长尾分组
# ==================================================

support = data[
    "E6_train_support"
].to_numpy()

valid = data[
    "E6_valid"
].to_numpy(dtype=bool)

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


# ==================================================
# 13. 评价所有单模型与融合模型
# ==================================================

for name, (method, w) in selected.items():

    print("=" * 60)

    print("当前评价模型：", name)

    print("=" * 60)

    matrix = P if method == "soft" else R

    scores = blend(
        matrix,
        w
    )

    prediction_data[name] = scores

    # --------------------------------------------------
    # 13.1 保存模型权重
    # --------------------------------------------------

    weight_result = {
        "model": name,

        "method": method
    }

    for model_name, weight in zip(
        MODEL_NAMES, w
    ):

        weight_result[
            f"weight_{model_name}"
        ] = weight

    weight_results.append(weight_result)

    # --------------------------------------------------
    # 13.2 开发集确定阈值
    # --------------------------------------------------

    dev_thresholds = find_thresholds(
        y[fit_mask],
        scores[fit_mask]
    )

    # --------------------------------------------------
    # 13.3 后半段验证集固定阈值评价
    # --------------------------------------------------

    for strategy, threshold in dev_thresholds.items():

        result = evaluate(

            y[check_mask],

            scores[check_mask],

            amount[check_mask],

            threshold
        )

        result.update({

            "model": name,

            "strategy": strategy
        })

        check_results.append(result)

    # --------------------------------------------------
    # 13.4 完整验证集探索性评价
    # 用于与之前的全部实验比较
    # 不用于重新选择融合权重
    # --------------------------------------------------

    full_thresholds = find_thresholds(
        y,
        scores
    )

    for strategy, threshold in full_thresholds.items():

        result = evaluate(

            y,

            scores,

            amount,

            threshold
        )

        result.update({

            "model": name,

            "strategy": strategy
        })

        full_results.append(result)

    # --------------------------------------------------
    # 13.5 后半段验证集分组评价
    # 使用开发集确定的全局业务阈值
    # --------------------------------------------------

    threshold = dev_thresholds["fpr1"]

    for group_name, group_mask in groups.items():

        mask = check_mask & group_mask

        if mask.sum() == 0:
            continue

        result = evaluate(

            y[mask],

            scores[mask],

            amount[mask],

            threshold
        )

        result.update({

            "model": name,

            "group": group_name,

            "transaction_count": int(
                mask.sum()
            ),

            "fraud_count": int(
                y[mask].sum()
            )
        })

        group_results.append(result)


# ==================================================
# 14. 保存实验结果
# ==================================================

full_report = pd.DataFrame(
    full_results
)

check_report = pd.DataFrame(
    check_results
)

group_report = pd.DataFrame(
    group_results
)

weight_report = pd.DataFrame(
    weight_results
)

full_report.to_csv(

    BASE_DIR / "voting_full_comparison.csv",

    index=False
)

check_report.to_csv(

    BASE_DIR / "voting_temporal_check.csv",

    index=False
)

group_report.to_csv(

    BASE_DIR / "voting_group_comparison.csv",

    index=False
)

weight_report.to_csv(

    BASE_DIR / "voting_selected_weights.csv",

    index=False
)

prediction_data.to_parquet(

    BASE_DIR / "voting_val_scores.parquet"
)


# ==================================================
# 15. 生成完整验证集综合排行榜
# ==================================================

def build_summary(report):

    summary = report[
        report["strategy"] == "default"
    ][[
        "model",
        "ap",
        "roc_auc"
    ]].copy()

    for strategy in [
        "max_f1",
        "p80",
        "fpr1"
    ]:

        subset = report[
            report["strategy"] == strategy
        ][[
            "model",
            "precision",
            "recall",
            "f1",
            "fpr",
            "amount_recall",
            "threshold"
        ]].copy()

        subset = subset.rename(
            columns={
                col: f"{strategy}_{col}"
                for col in subset.columns
                if col != "model"
            }
        )

        summary = summary.merge(

            subset,

            on="model",

            how="left"
        )

    return summary


full_summary = build_summary(
    full_report
)

check_summary = build_summary(
    check_report
)

full_summary = full_summary.sort_values(

    ["fpr1_recall", "ap"],

    ascending=False
)

full_summary.to_csv(

    BASE_DIR / "voting_full_summary.csv",

    index=False
)

check_summary.to_csv(

    BASE_DIR / "voting_temporal_summary.csv",

    index=False
)


# ==================================================
# 16. 输出融合权重
# ==================================================

print("=" * 100)

print("最终候选模型权重")

print("=" * 100)

print(
    weight_report
    .round(6)
    .to_string(index=False)
)


# ==================================================
# 17. 输出完整验证集排行榜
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

print("完整验证集探索性排行榜")

print("=" * 100)

print(

    full_summary[show_cols]

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 18. 输出时间顺序评价结果
# ==================================================

print("=" * 100)

print("后半段验证集固定阈值评价")

print("=" * 100)

print(

    check_report[
        check_report["strategy"] == "fpr1"
    ][[
        "model",

        "ap",

        "roc_auc",

        "precision",

        "recall",

        "f1",

        "fpr",

        "amount_recall",

        "tp",

        "fp"
    ]]

    .sort_values(
        "recall",
        ascending=False
    )

    .round(6)

    .to_string(index=False)
)


# ==================================================
# 19. 输出冷启动和长尾评价
# ==================================================

for group_name in [
    "cold_start",
    "long_tail"
]:

    subset = group_report[
        group_report["group"] == group_name
    ]

    print("=" * 100)

    print(
        "后半段验证集分组评价：",
        group_name
    )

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
# 20. 实验完成
# ==================================================

print("=" * 60)

print("Voting集成学习全部完成")

print(
    "权重搜索实验数量：",
    len(search_report)
)

print(
    "最终评价模型数量：",
    len(selected)
)

print("融合权重仅在较早验证集搜索")

print("较晚验证集使用固定阈值评价")

print("没有重新训练基模型")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验结果已保存")

print("=" * 60)s