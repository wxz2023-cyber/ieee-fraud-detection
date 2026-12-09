from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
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

y_train = train.pop("isFraud")
y_val = val.pop("isFraud").astype("int8")

train.pop("TransactionID")
val_ids = val.pop("TransactionID")

X_train = train
X_val = val

assert X_train.columns.equals(X_val.columns)
assert X_val.shape[1] == 432

print("验证集样本数量：", len(y_val))

# ==================================================
# 2. 恢复 V1 的类别特征编码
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

for col in categorical_cols:

    X_train[col] = X_train[col].astype(
        "category"
    )

    X_val[col] = pd.Categorical(
        X_val[col],
        categories=X_train[col].cat.categories
    )

# ==================================================
# 3. 加载 V1 模型
# ==================================================

print("=" * 60)
print("加载 V1 模型")
print("=" * 60)

model = lgb.Booster(
    model_file=str(
        BASE_DIR / "lightgbm_v1_model.txt"
    )
)

assert model.feature_name() == X_val.columns.tolist()

v1_prob = model.predict(X_val)

# 验证是否恢复了之前的预测结果
baseline = pd.read_csv(
    BASE_DIR / "lightgbm_v1_metrics.csv"
)

original_ap = baseline["ap"].iloc[0]

current_ap = average_precision_score(
    y_val, v1_prob
)

print("原始 V1 AP：", original_ap)
print("重新预测 AP：", current_ap)

assert np.isclose(
    original_ap,
    current_ap,
    atol=1e-8,
    rtol=0
), "V1 预测结果与原始实验不一致"

# ==================================================
# 4. 保存 V1 验证集预测结果
# ==================================================

pd.DataFrame({
    "TransactionID": val_ids,
    "isFraud": y_val,
    "fraud_score": v1_prob
}).to_csv(
    BASE_DIR / "lightgbm_V1_predictions.csv",
    index=False
)

# ==================================================
# 5. 读取之前 V4 的预测结果
# ==================================================

model_predictions = {
    "V1": v1_prob
}

for name in [
    "V4_A",
    "V4_B",
    "V4_C",
    "V4_D"
]:

    predictions = pd.read_csv(
        BASE_DIR /
        f"lightgbm_{name}_predictions.csv"
    )

    # 根据交易ID对齐预测结果
    predictions = predictions.set_index(
        "TransactionID",
        verify_integrity=True
    )

    predictions = predictions.loc[
        val_ids.to_numpy()
    ]

    assert np.array_equal(
        predictions["isFraud"].to_numpy(),
        y_val.to_numpy()
    )

    model_predictions[name] = (
        predictions["fraud_score"].to_numpy()
    )

print("全部模型预测结果读取完成")

# ==================================================
# 6. 定义固定阈值评价函数
# ==================================================

def evaluate_threshold(y_true, scores, threshold):

    y = np.asarray(y_true)
    scores = np.asarray(scores)

    pred = scores >= threshold

    tp = np.sum((y == 1) & pred)
    fp = np.sum((y == 0) & pred)

    fn = np.sum((y == 1) & ~pred)
    tn = np.sum((y == 0) & ~pred)

    precision = tp / max(tp + fp, 1)

    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * tp /
        max(2 * tp + fp + fn, 1)
    )

    fpr = fp / max(fp + tn, 1)

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    }


# ==================================================
# 7. 搜索全部有效分类阈值
# ==================================================

def search_thresholds(y_true, scores):

    y = np.asarray(y_true)
    scores = np.asarray(scores)

    assert np.isfinite(scores).all()

    # 按照风险分数从高到低排列
    order = np.argsort(
        -scores,
        kind="stable"
    )

    sorted_scores = scores[order]
    sorted_y = y[order]

    total_positive = np.sum(y == 1)
    total_negative = np.sum(y == 0)

    # 每增加一笔预测欺诈交易，
    # 计算累计TP和FP
    tp = np.cumsum(sorted_y == 1)
    fp = np.cumsum(sorted_y == 0)

    # 相同分数的交易必须一起分类
    last = np.r_[
        sorted_scores[:-1] != sorted_scores[1:],
        True
    ]

    tp = tp[last]
    fp = fp[last]

    thresholds = sorted_scores[last]

    fn = total_positive - tp
    tn = total_negative - fp

    precision = tp / (tp + fp)

    recall = tp / total_positive

    f1 = 2 * tp / (2 * tp + fp + fn)

    fpr = fp / total_negative

    return pd.DataFrame({

        "threshold": thresholds,

        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,

        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    })


# ==================================================
# 8. 对五个模型分别进行阈值优化
# ==================================================

results = []

for name, scores in model_predictions.items():

    print("=" * 60)
    print("当前模型：", name)
    print("=" * 60)

    scores = np.asarray(scores)

    ap = average_precision_score(
        y_val, scores
    )

    roc_auc = roc_auc_score(
        y_val, scores
    )

    report = search_thresholds(
        y_val, scores
    )

    print("候选阈值数量：", len(report))

    # 保存所有阈值的结果
    report.to_csv(
        BASE_DIR /
        f"lightgbm_{name}_threshold_report.csv",
        index=False
    )

    # ----------------------------------------------
    # 8.1 原始阈值0.5
    # ----------------------------------------------

    default_result = evaluate_threshold(
        y_val,
        scores,
        threshold=0.5
    )

    candidates = {
        "default": default_result
    }

    # ----------------------------------------------
    # 8.2 V5-A：寻找最大F1
    # ----------------------------------------------

    best_f1 = report.sort_values(
        ["f1", "precision", "threshold"],
        ascending=False
    ).iloc[0]

    candidates["max_f1"] = best_f1.to_dict()

    # ----------------------------------------------
    # 8.3 V5-B：Precision >= 80%
    # ----------------------------------------------

    precision_candidates = report[
        report["precision"] >= 0.80
    ]

    if not precision_candidates.empty:

        best_precision = (
            precision_candidates
            .sort_values(
                ["recall", "precision"],
                ascending=False
            )
            .iloc[0]
        )

        candidates["precision_ge_80"] = (
            best_precision.to_dict()
        )

    # ----------------------------------------------
    # 8.4 V5-C：FPR <= 1%
    # ----------------------------------------------

    fpr_candidates = report[
        report["fpr"] <= 0.01
    ]

    if not fpr_candidates.empty:

        best_fpr = (
            fpr_candidates
            .sort_values(
                ["recall", "fpr"],
                ascending=[False, True]
            )
            .iloc[0]
        )

        candidates["fpr_le_1pct"] = (
            best_fpr.to_dict()
        )

    else:

        # 如果没有任何有效阈值满足约束，
        # 则采用全部放行的决策作为保底
        candidates["fpr_le_1pct"] = (
            evaluate_threshold(
                y_val,
                scores,
                threshold=np.inf
            )
        )

    # ----------------------------------------------
    # 8.5 保存当前模型的各个方案
    # ----------------------------------------------

    for strategy, result in candidates.items():

        result["model"] = name
        result["strategy"] = strategy

        result["ap"] = ap
        result["roc_auc"] = roc_auc

        results.append(result)

# ==================================================
# 9. 汇总全部实验结果
# ==================================================

comparison = pd.DataFrame(results)

show_cols = [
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

strategies = {
    "default": "原始阈值0.5",
    "max_f1": "最大F1方案",
    "precision_ge_80": "精确率不低于80%",
    "fpr_le_1pct": "误报率不超过1%"
}

for strategy, title in strategies.items():

    print("=" * 100)
    print(title)
    print("=" * 100)

    subset = comparison[
        comparison["strategy"] == strategy
    ]

    print(
        subset[show_cols]
        .round(6)
        .to_string(index=False)
    )

# ==================================================
# 10. 输出综合最优F1方案
# ==================================================

best = comparison[
    comparison["strategy"] == "max_f1"
].sort_values(
    "f1",
    ascending=False
).iloc[0]

print("=" * 60)
print("全局最优F1方案")
print("=" * 60)

print("模型：", best["model"])
print("分类阈值：", best["threshold"])
print("Precision：", best["precision"])
print("Recall：", best["recall"])
print("F1：", best["f1"])
print("AP：", best["ap"])
print("FPR：", best["fpr"])

# ==================================================
# 11. 保存实验结果
# ==================================================

comparison.to_csv(
    BASE_DIR / "lightgbm_v5_comparison.csv",
    index=False
)

print("=" * 60)
print("V5 全部实验完成")
print("没有重新训练模型")
print("原始数据未被修改")
print("测试集未参与实验")
print("=" * 60)