from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    auc
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 1. 读取验证集
# ==================================================

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet",
    columns=[
        "TransactionID",
        "TransactionAmt",
        "isFraud"
    ]
)

val = val.set_index(
    "TransactionID",
    verify_integrity=True
)

y_true = val["isFraud"].to_numpy()

amount = val["TransactionAmt"].to_numpy(
    dtype="float64"
)

assert np.isin(y_true, [0, 1]).all()
assert np.isfinite(amount).all()
assert (amount >= 0).all()

print("=" * 60)
print("验证集基本情况")
print("=" * 60)

print("交易数量：", len(val))
print("正常交易数量：", (y_true == 0).sum())
print("欺诈交易数量：", (y_true == 1).sum())

print(
    "欺诈交易总金额：",
    amount[y_true == 1].sum()
)


# ==================================================
# 2. 定义需要评价的模型
# ==================================================

model_files = {
    "V1": "lightgbm_V1_predictions.csv",

    "V4_A": "lightgbm_V4_A_predictions.csv",
    "V4_B": "lightgbm_V4_B_predictions.csv",
    "V4_C": "lightgbm_V4_C_predictions.csv",
    "V4_D": "lightgbm_V4_D_predictions.csv",

    "V6_A": "lightgbm_V6_A_predictions.csv",
    "V6_B": "lightgbm_V6_B_predictions.csv",

    "V7_A": "lightgbm_V7_A_predictions.csv",
    "V7_B": "lightgbm_V7_B_predictions.csv",

    "V8_A": "lightgbm_V8_A_predictions.csv",
    "V8_B": "lightgbm_V8_B_predictions.csv"
}


# ==================================================
# 3. 定义统一模型评价函数
# ==================================================

def evaluate_model(y, scores, amount, threshold):

    pred = scores >= threshold

    # 混淆矩阵
    tp = np.sum((y == 1) & pred)
    fp = np.sum((y == 0) & pred)

    fn = np.sum((y == 1) & ~pred)
    tn = np.sum((y == 0) & ~pred)

    # 准确率
    accuracy = (tp + tn) / len(y)

    # 精确率
    precision = tp / max(tp + fp, 1)

    # 召回率
    recall = tp / max(tp + fn, 1)

    # F1
    f1 = 2 * tp / max(
        2 * tp + fp + fn, 1
    )

    # 正常交易误报率
    fpr = fp / max(fp + tn, 1)

    # --------------------------------------------------
    # 金融业务指标
    # --------------------------------------------------

    # 全部真实欺诈交易金额
    total_fraud_amount = amount[
        y == 1
    ].sum()

    # 成功识别的欺诈交易金额
    detected_fraud_amount = amount[
        (y == 1) & pred
    ].sum()

    # 未能识别的欺诈交易金额
    missed_fraud_amount = amount[
        (y == 1) & ~pred
    ].sum()

    # 被误判为欺诈的正常交易金额
    false_positive_amount = amount[
        (y == 0) & pred
    ].sum()

    # 金额召回率
    amount_recall = (
        detected_fraud_amount / total_fraud_amount
        if total_fraud_amount > 0
        else np.nan
    )

    return {
        "threshold": threshold,

        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,

        "amount_recall": amount_recall,

        "total_fraud_amount": total_fraud_amount,

        "detected_fraud_amount": detected_fraud_amount,

        "missed_fraud_amount": missed_fraud_amount,

        "false_positive_amount": false_positive_amount,

        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


# ==================================================
# 4. 搜索全部有效分类阈值
# ==================================================

def search_thresholds(y, scores):

    # 根据欺诈风险分数降序排序
    order = np.argsort(
        -scores,
        kind="stable"
    )

    sorted_y = y[order]
    sorted_scores = scores[order]

    total_positive = np.sum(y == 1)
    total_negative = np.sum(y == 0)

    # 累计计算TP和FP
    tp = np.cumsum(sorted_y == 1)
    fp = np.cumsum(sorted_y == 0)

    # 相同预测分数必须一起分类
    last = np.r_[
        sorted_scores[:-1] != sorted_scores[1:],
        True
    ]

    tp = tp[last]
    fp = fp[last]

    thresholds = sorted_scores[last]

    fn = total_positive - tp

    precision = tp / (tp + fp)

    recall = tp / total_positive

    f1 = 2 * tp / (2 * tp + fp + fn)

    fpr = fp / total_negative

    return pd.DataFrame({

        "threshold": thresholds,

        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr

    })


# ==================================================
# 5. 搜索不同业务策略的最优阈值
# ==================================================

def find_best_thresholds(y, scores):

    report = search_thresholds(
        y,
        scores
    )

    strategies = {

        "default": 0.5

    }

    # --------------------------------------------------
    # 策略一：最大化F1
    # --------------------------------------------------

    best_f1 = report.sort_values(
        ["f1", "precision", "threshold"],
        ascending=False
    ).iloc[0]

    strategies["max_f1"] = float(
        best_f1["threshold"]
    )

    # --------------------------------------------------
    # 策略二：精确率不低于80%
    # 在此基础上最大化召回率
    # --------------------------------------------------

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

    else:

        print("没有阈值满足80%精确率约束")

    # --------------------------------------------------
    # 策略三：误报率不超过1%
    # 在此基础上最大化召回率
    # --------------------------------------------------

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
# 6. 依次读取各模型预测结果
# ==================================================

results = []

evaluated_models = []

for model_name, filename in model_files.items():

    path = BASE_DIR / filename

    if not path.exists():

        print("跳过尚未生成的文件：", filename)

        continue

    print("=" * 60)
    print("当前评价模型：", model_name)
    print("=" * 60)

    # 读取模型预测结果
    predictions = pd.read_csv(
        path,
        float_precision="round_trip"
    )

    predictions = predictions.set_index(
        "TransactionID",
        verify_integrity=True
    )

    # --------------------------------------------------
    # 6.1 检查数据是否一致
    # --------------------------------------------------

    assert len(predictions) == len(val)

    assert predictions.index.difference(
        val.index
    ).empty

    # 按照交易编号重新排列
    predictions = predictions.loc[val.index]

    # 检查真实标签是否一致
    assert np.array_equal(
        predictions["isFraud"].to_numpy(),
        y_true
    )

    scores = predictions[
        "fraud_score"
    ].to_numpy(dtype="float64")

    assert np.isfinite(scores).all()

    # --------------------------------------------------
    # 6.2 计算模型排序指标
    # --------------------------------------------------

    ap = average_precision_score(
        y_true,
        scores
    )

    roc_auc = roc_auc_score(
        y_true,
        scores
    )

    p, r, _ = precision_recall_curve(
        y_true,
        scores
    )

    pr_auc = auc(r, p)

    # --------------------------------------------------
    # 6.3 搜索最优分类阈值
    # --------------------------------------------------

    strategies = find_best_thresholds(
        y_true,
        scores
    )

    # --------------------------------------------------
    # 6.4 计算不同策略的评价指标
    # --------------------------------------------------

    for strategy, threshold in strategies.items():

        result = evaluate_model(

            y_true,

            scores,

            amount,

            threshold

        )

        result.update({

            "model": model_name,

            "strategy": strategy,

            "ap": ap,

            "roc_auc": roc_auc,

            "pr_auc": pr_auc

        })

        results.append(result)

    evaluated_models.append(model_name)

    print("AP：", ap)
    print("ROC-AUC：", roc_auc)
    print("评价完成")


# ==================================================
# 7. 汇总所有模型评价结果
# ==================================================

if not results:

    raise RuntimeError(
        "未找到任何模型预测文件"
    )

comparison = pd.DataFrame(results)

comparison.to_csv(

    BASE_DIR / "fraud_model_comparison.csv",

    index=False

)

show_cols = [

    "model",

    "threshold",

    "accuracy",

    "precision",

    "recall",

    "f1",

    "fpr",

    "amount_recall",

    "ap",

    "roc_auc"

]


# ==================================================
# 8. 不同业务场景下的模型对比
# ==================================================

strategy_names = {

    "default": "固定阈值0.5",

    "max_f1": "最大F1策略",

    "precision_ge_80": "精确率不低于80%",

    "fpr_le_1pct": "误报率不超过1%"

}

for strategy, title in strategy_names.items():

    subset = comparison[
        comparison["strategy"] == strategy
    ]

    print("=" * 100)

    print(title)

    print("=" * 100)

    if subset.empty:

        print("没有满足条件的模型")

        continue

    subset = subset.sort_values(

        "recall",

        ascending=False

    )

    print(

        subset[show_cols]

        .round(6)

        .to_string(index=False)

    )


# ==================================================
# 9. 建立综合模型评价排行榜
# ==================================================

summary = comparison[
    comparison["strategy"] == "default"
][[

    "model",

    "ap",

    "roc_auc",

    "pr_auc"

]].copy()

for strategy, prefix in [

    ("max_f1", "max_f1"),

    ("precision_ge_80", "p80"),

    ("fpr_le_1pct", "fpr1")

]:

    subset = comparison[
        comparison["strategy"] == strategy
    ][[

        "model",

        "precision",

        "recall",

        "f1",

        "amount_recall",

        "threshold"

    ]].copy()

    subset = subset.rename(columns={

        "precision": f"{prefix}_precision",

        "recall": f"{prefix}_recall",

        "f1": f"{prefix}_f1",

        "amount_recall": f"{prefix}_amount_recall",

        "threshold": f"{prefix}_threshold"

    })

    summary = summary.merge(

        subset,

        on="model",

        how="left"

    )


# ==================================================
# 10. 按照业务约束下的召回率进行排序
# ==================================================

summary = summary.sort_values(

    ["fpr1_recall", "ap"],

    ascending=False

)

summary.to_csv(

    BASE_DIR / "fraud_model_summary.csv",

    index=False

)

print("=" * 100)

print("综合模型评价排行榜")

print("=" * 100)

print(

    summary[[

        "model",

        "ap",

        "roc_auc",

        "max_f1_f1",

        "p80_recall",

        "fpr1_recall",

        "fpr1_amount_recall"

    ]]

    .round(6)

    .to_string(index=False)

)


# ==================================================
# 11. 分别输出不同指标下的最优模型
# ==================================================

ranking_metrics = {

    "ap": "AP最高模型",

    "roc_auc": "ROC-AUC最高模型",

    "max_f1_f1": "F1最高模型",

    "p80_recall": "精确率不低于80%时召回率最高模型",

    "fpr1_recall": "误报率不超过1%时召回率最高模型",

    "fpr1_amount_recall": "1%误报约束召回率策略下金额召回率最高模型"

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
# 12. 完成评价
# ==================================================

print("=" * 60)

print("全部评价完成")

print("参与评价的模型：", evaluated_models)

print("参与评价的模型数量：", len(evaluated_models))

print("没有重新训练模型")

print("测试集未参与评价")

print("原始数据未被修改")

print("评价结果已保存")

print("=" * 60)