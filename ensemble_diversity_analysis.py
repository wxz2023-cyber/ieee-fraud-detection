from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 1. 读取训练集与验证集
# ==================================================

entity_fields = [
    "card1",
    "card2",
    "addr1",
    "P_emaildomain"
]

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet",
    columns=entity_fields
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet",
    columns=entity_fields + [
        "TransactionID",
        "TransactionAmt",
        "isFraud"
    ]
)

val = val.set_index("TransactionID")

assert val.index.is_unique

y = val["isFraud"].to_numpy(dtype="int8")

amount = val["TransactionAmt"].to_numpy(
    dtype="float64"
)

assert np.isin(y, [0, 1]).all()
assert np.isfinite(amount).all()
assert (amount >= 0).all()

print("验证集交易数量：", len(val))
print("验证集欺诈交易数量：", y.sum())


# ==================================================
# 2. 定义五个候选模型
# ==================================================

model_files = {

    "LGB": (
        "V10_V9A_T2",
        "lightgbm_V10_V9A_T2_predictions.csv"
    ),

    "XGB_C": (
        "XGB_C",
        "XGB_C_predictions_corrected.csv"
    ),

    "XGB_D": (
        "XGB_D",
        "XGB_D_predictions_corrected.csv"
    ),

    "CAT_C": (
        "CAT_C",
        "CAT_C_predictions.csv"
    ),

    "CAT_D": (
        "CAT_D",
        "CAT_D_predictions.csv"
    )
}

summary = pd.read_csv(
    BASE_DIR / "traditional_models_summary.csv",
    float_precision="round_trip"
).set_index("model")

assert summary.index.is_unique

scores_dict = {}
thresholds_dict = {}
pred_dict = {}


# ==================================================
# 3. 读取并对齐模型预测结果
# ==================================================

for name, config in model_files.items():

    original_name, filename = config

    predictions = pd.read_csv(
        BASE_DIR / filename,
        float_precision="round_trip"
    )

    predictions = predictions.set_index(
        "TransactionID"
    )

    assert predictions.index.is_unique

    assert len(predictions) == len(val)

    assert predictions.index.difference(
        val.index
    ).empty

    # 确保所有模型预测的是相同交易
    predictions = predictions.loc[val.index]

    assert np.array_equal(
        predictions["isFraud"].to_numpy(),
        y
    )

    scores = predictions[
        "fraud_score"
    ].to_numpy(dtype="float64")

    assert np.isfinite(scores).all()

    assert (
        (scores >= 0) & (scores <= 1)
    ).all()

    # 验证保存的预测结果与排行榜一致
    ap = average_precision_score(y, scores)

    recorded_ap = float(
        summary.loc[original_name, "ap"]
    )

    assert abs(ap - recorded_ap) < 1e-5

    # 读取之前确定的全局1%误报约束阈值
    threshold = float(
        summary.loc[
            original_name,
            "fpr1_threshold"
        ]
    )

    assert not np.isnan(threshold)

    scores_dict[name] = scores

    thresholds_dict[name] = threshold

    pred_dict[name] = scores >= threshold

    fpr = np.sum(
        (y == 0) & pred_dict[name]
    ) / np.sum(y == 0)

    assert fpr <= 0.01 + 1e-12

    print("=" * 60)
    print("模型：", name)
    print("AP：", ap)
    print("分类阈值：", threshold)
    print("实际FPR：", fpr)
    print("预测文件检查：通过")


# ==================================================
# 4. 构建E6代理实体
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


train_entity = build_entity(
    train, entity_fields
)

val_entity = build_entity(
    val, entity_fields
)

train_counts = train_entity.value_counts()

support = (
    val_entity.map(train_counts)
    .fillna(0)
    .to_numpy(dtype="int64")
)

valid = val_entity.notna().to_numpy()

groups = {

    "all": np.ones(len(val), dtype=bool),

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
    for name, mask in groups.items()
    if name != "all"
) == len(val)

print("=" * 60)
print("E6分组统计")
print("=" * 60)

for name, mask in groups.items():

    print(
        name,
        "交易数量：", mask.sum(),
        "欺诈数量：", y[mask].sum()
    )


# ==================================================
# 5. 构建预测分数矩阵
# ==================================================

score_matrix = pd.DataFrame(
    scores_dict,
    index=val.index
)

print("=" * 60)
print("预测分数矩阵维度：", score_matrix.shape)
print("=" * 60)

print(score_matrix.head())


# ==================================================
# 6. 计算模型预测相关性
# ==================================================

pearson = score_matrix.corr(
    method="pearson"
)

spearman = score_matrix.corr(
    method="spearman"
)

print("=" * 80)
print("Pearson预测分数相关系数")
print("=" * 80)

print(pearson.round(6))

print("=" * 80)
print("Spearman风险排序相关系数")
print("=" * 80)

print(spearman.round(6))

pearson.to_csv(
    BASE_DIR / "ensemble_pearson.csv"
)

spearman.to_csv(
    BASE_DIR / "ensemble_spearman.csv"
)


# ==================================================
# 7. 定义安全除法
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


# ==================================================
# 8. 分析两个模型的互补性
# ==================================================

def analyze_pair(name_a, name_b, group_name, mask):

    y_group = y[mask]

    amt = amount[mask]

    pred_a = pred_dict[name_a][mask]

    pred_b = pred_dict[name_b][mask]

    positive = y_group == 1

    negative = y_group == 0

    # 两个模型分别正确识别的欺诈交易
    tp_a = positive & pred_a

    tp_b = positive & pred_b

    # 两个模型分别误报的正常交易
    fp_a = negative & pred_a

    fp_b = negative & pred_b

    # ----------------------------------------------
    # 8.1 欺诈交易识别的重叠情况
    # ----------------------------------------------

    common_tp = tp_a & tp_b

    only_a_tp = tp_a & ~tp_b

    only_b_tp = tp_b & ~tp_a

    union_tp = tp_a | tp_b

    both_missed = (
        positive & ~pred_a & ~pred_b
    )

    # ----------------------------------------------
    # 8.2 正常交易误报的重叠情况
    # ----------------------------------------------

    common_fp = fp_a & fp_b

    only_a_fp = fp_a & ~fp_b

    only_b_fp = fp_b & ~fp_a

    union_fp = fp_a | fp_b

    # ----------------------------------------------
    # 8.3 计算金额指标
    # ----------------------------------------------

    total_fraud_amount = amt[positive].sum()

    only_b_fraud_amount = amt[
        only_b_tp
    ].sum()

    # ----------------------------------------------
    # 8.4 计算相关系数
    # ----------------------------------------------

    local_scores = score_matrix.loc[
        mask, [name_a, name_b]
    ]

    pearson_corr = local_scores.corr(
        method="pearson"
    ).iloc[0, 1]

    spearman_corr = local_scores.corr(
        method="spearman"
    ).iloc[0, 1]

    # ----------------------------------------------
    # 8.5 汇总结果
    # ----------------------------------------------

    result = {

        "group": group_name,

        "model_a": name_a,

        "model_b": name_b,

        "transaction_count": int(mask.sum()),

        "fraud_count": int(positive.sum()),

        "pearson": pearson_corr,

        "spearman": spearman_corr,

        "tp_a": int(tp_a.sum()),

        "tp_b": int(tp_b.sum()),

        "common_tp": int(common_tp.sum()),

        "only_a_tp": int(only_a_tp.sum()),

        "only_b_tp": int(only_b_tp.sum()),

        "both_missed": int(both_missed.sum()),

        "union_tp": int(union_tp.sum()),

        "tp_jaccard": safe_divide(
            common_tp.sum(),
            union_tp.sum()
        ),

        "fp_a": int(fp_a.sum()),

        "fp_b": int(fp_b.sum()),

        "common_fp": int(common_fp.sum()),

        "only_a_fp": int(only_a_fp.sum()),

        "only_b_fp": int(only_b_fp.sum()),

        "fp_jaccard": safe_divide(
            common_fp.sum(),
            union_fp.sum()
        ),

        "union_recall": safe_divide(
            union_tp.sum(),
            positive.sum()
        ),

        "union_precision": safe_divide(
            union_tp.sum(),
            union_tp.sum() + union_fp.sum()
        ),

        "union_fpr": safe_divide(
            union_fp.sum(),
            negative.sum()
        ),

        "union_amount_recall": safe_divide(
            amt[union_tp].sum(),
            total_fraud_amount
        ),

        "only_b_fraud_amount": (
            only_b_fraud_amount
        ),

        "extra_tp_per_extra_fp": safe_divide(
            only_b_tp.sum(),
            only_b_fp.sum()
        )
    }

    return result


# ==================================================
# 9. 依次分析所有模型组合
# ==================================================

pair_results = []

model_names = list(scores_dict.keys())

for name_a, name_b in combinations(
    model_names, 2
):

    for group_name, mask in groups.items():

        result = analyze_pair(

            name_a,

            name_b,

            group_name,

            mask
        )

        pair_results.append(result)

pair_report = pd.DataFrame(pair_results)

pair_report.to_csv(

    BASE_DIR / "ensemble_pairwise_overlap.csv",

    index=False
)


# ==================================================
# 10. 输出以LightGBM为基准的互补性分析
# ==================================================

show_cols = [

    "model_b",

    "fraud_count",

    "tp_a",

    "tp_b",

    "common_tp",

    "only_a_tp",

    "only_b_tp",

    "only_b_fp",

    "tp_jaccard",

    "union_recall",

    "union_fpr"
]

for group_name in [
    "all",
    "cold_start",
    "long_tail",
    "medium",
    "head",
    "missing"
]:

    subset = pair_report[

        (pair_report["model_a"] == "LGB")

        & (pair_report["group"] == group_name)
    ]

    subset = subset.sort_values(
        "only_b_tp",
        ascending=False
    )

    print("=" * 120)

    print(
        "以LightGBM为基准的互补性分析：",
        group_name
    )

    print("=" * 120)

    print(

        subset[show_cols]

        .round(6)

        .to_string(index=False)
    )


# ==================================================
# 11. 相同子群体误报率下的模型比较
# ==================================================

def evaluate_fixed_fpr(
    y_group,
    scores,
    amt,
    fpr_limit=0.01
):

    positive = np.sum(y_group == 1)

    negative = np.sum(y_group == 0)

    if positive == 0 or negative == 0:
        return None

    order = np.argsort(
        -scores,
        kind="stable"
    )

    sorted_y = y_group[order]

    sorted_scores = scores[order]

    # 相同预测分数必须一起分类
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

    candidate_thresholds = sorted_scores[last]

    feasible = np.flatnonzero(
        fp / negative <= fpr_limit
    )

    # 在可行阈值中最大化召回率
    # 相同召回率优先选择误报更少的阈值
    if len(feasible) > 0:

        max_tp = tp[feasible].max()

        best = feasible[
            tp[feasible] == max_tp
        ][0]

        threshold = candidate_thresholds[best]

    else:

        threshold = np.inf

    pred = scores >= threshold

    tp_final = np.sum(
        (y_group == 1) & pred
    )

    fp_final = np.sum(
        (y_group == 0) & pred
    )

    return {

        "threshold": threshold,

        "precision": safe_divide(
            tp_final,
            tp_final + fp_final
        ),

        "recall": tp_final / positive,

        "fpr": fp_final / negative,

        "amount_recall": safe_divide(
            amt[(y_group == 1) & pred].sum(),
            amt[y_group == 1].sum()
        ),

        "ap": average_precision_score(
            y_group, scores
        ),

        "roc_auc": roc_auc_score(
            y_group, scores
        ),

        "tp": int(tp_final),

        "fp": int(fp_final)
    }


# ==================================================
# 12. 对冷启动和长尾群体进行公平比较
# ==================================================

local_results = []

for group_name in [
    "cold_start",
    "long_tail"
]:

    mask = groups[group_name]

    for name, scores in scores_dict.items():

        result = evaluate_fixed_fpr(

            y[mask],

            scores[mask],

            amount[mask],

            fpr_limit=0.01
        )

        if result is None:
            continue

        result.update({

            "model": name,

            "group": group_name
        })

        local_results.append(result)

local_report = pd.DataFrame(local_results)

local_report.to_csv(

    BASE_DIR / "ensemble_subgroup_fixed_fpr.csv",

    index=False
)

for group_name in [
    "cold_start",
    "long_tail"
]:

    subset = local_report[

        local_report["group"] == group_name

    ].sort_values(

        "recall",

        ascending=False
    )

    print("=" * 100)

    print(
        "相同子群体1%误报约束：",
        group_name
    )

    print("=" * 100)

    print(

        subset[[

            "model",

            "precision",

            "recall",

            "fpr",

            "ap",

            "roc_auc",

            "amount_recall",

            "tp",

            "fp"
        ]]

        .round(6)

        .to_string(index=False)
    )


# ==================================================
# 13. 保存对齐后的预测分数
# ==================================================

ensemble_data = score_matrix.copy()

ensemble_data["isFraud"] = y

ensemble_data["TransactionAmt"] = amount

ensemble_data["E6_train_support"] = support

ensemble_data["E6_valid"] = valid.astype("int8")

ensemble_data.to_parquet(

    BASE_DIR / "ensemble_val_scores.parquet",

    index=True
)


# ==================================================
# 14. 实验完成
# ==================================================

print("=" * 60)

print("模型互补性分析全部完成")

print("候选模型数量：", len(model_names))

print("模型两两组合数量：", len(list(
    combinations(model_names, 2)
)))

print("没有重新训练任何模型")

print("使用修正后的XGBoost预测结果")

print("全部预测文件AP检查通过")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验结果已保存")

print("=" * 60)