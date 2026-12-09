from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 1. 定义六种代理实体方案
# ==================================================

ENTITY_SCHEMES = {
    "E1": ["card1"],

    "E2": ["card1", "card2"],

    "E3": ["card1", "card2", "card3", "card5"],

    "E4": ["card1", "addr1"],

    "E5": ["card1", "card2", "addr1"],

    "E6": [
        "card1",
        "card2",
        "addr1",
        "P_emaildomain"
    ]
}

GROUPS = [
    "cold_start",
    "long_tail",
    "medium",
    "head",
    "missing"
]


# ==================================================
# 2. 读取训练集和验证集
# ==================================================

required_cols = sorted({
    col
    for cols in ENTITY_SCHEMES.values()
    for col in cols
})

train = pd.read_parquet(
    BASE_DIR / "train_split.parquet",
    columns=required_cols
)

val = pd.read_parquet(
    BASE_DIR / "val_split.parquet",
    columns=required_cols + [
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

print("训练集交易数量：", len(train))
print("验证集交易数量：", len(val))

print("验证集欺诈数量：", y_true.sum())
print("验证集整体欺诈率：", y_true.mean())


# ==================================================
# 3. 构建代理实体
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
# 4. 根据训练集历史记录进行分组
# ==================================================

def build_history_groups(
    train_entity,
    val_entity
):

    # 统计训练集实体出现次数
    train_counts = train_entity.value_counts()

    # 查询验证集实体在训练集中的出现次数
    support = val_entity.map(train_counts)

    # 未出现过的有效实体设为0
    support = support.fillna(0)

    support = support.to_numpy(dtype="int64")

    valid = val_entity.notna().to_numpy()

    # 默认设置为missing
    groups = np.full(
        len(val_entity),
        "missing",
        dtype=object
    )

    # 冷启动
    groups[
        valid & (support == 0)
    ] = "cold_start"

    # 长尾
    groups[
        valid
        & (support >= 1)
        & (support <= 4)
    ] = "long_tail"

    # 中频实体
    groups[
        valid
        & (support >= 5)
        & (support <= 19)
    ] = "medium"

    # 高频实体
    groups[
        valid & (support >= 20)
    ] = "head"

    assert np.isin(groups, GROUPS).all()

    return groups, support


# ==================================================
# 5. 定义安全除法
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


# ==================================================
# 6. 读取需要评价的模型
# ==================================================

model_files = {
    "V1": "lightgbm_V1_predictions.csv",

    "V6_B": "lightgbm_V6_B_predictions.csv",

    "V7_B": "lightgbm_V7_B_predictions.csv",

    "V8_A": "lightgbm_V8_A_predictions.csv",

    "V8_B": "lightgbm_V8_B_predictions.csv"
}

# 读取之前统一评价得到的业务阈值
summary = pd.read_csv(
    BASE_DIR / "fraud_model_summary.csv",
    float_precision="round_trip"
)

summary = summary.set_index(
    "model",
    verify_integrity=True
)

model_predictions = {}

model_thresholds = {}

for name, filename in model_files.items():

    predictions = pd.read_csv(
        BASE_DIR / filename,
        float_precision="round_trip"
    )

    predictions = predictions.set_index(
        "TransactionID",
        verify_integrity=True
    )

    # 检查是否属于同一个验证集
    assert len(predictions) == len(val)

    assert predictions.index.difference(
        val.index
    ).empty

    # 根据交易ID对齐
    predictions = predictions.loc[val.index]

    assert np.array_equal(
        predictions["isFraud"].to_numpy(),
        y_true
    )

    scores = predictions[
        "fraud_score"
    ].to_numpy(dtype="float64")

    assert np.isfinite(scores).all()

    model_predictions[name] = scores

    # 使用全验证集上FPR不超过1%的阈值
    model_thresholds[name] = float(
        summary.loc[name, "fpr1_threshold"]
    )

    print(
        "模型：", name,
        "分类阈值：", model_thresholds[name]
    )


# ==================================================
# 7. 定义分组数据分析函数
# ==================================================

def analyze_group(
    scheme,
    group_name,
    mask
):

    y = y_true[mask]

    amt = amount[mask]

    count = len(y)

    positive = int(np.sum(y == 1))

    negative = int(np.sum(y == 0))

    return {
        "scheme": scheme,

        "group": group_name,

        "transaction_count": count,

        "transaction_rate": (
            count / len(val)
        ),

        "fraud_count": positive,

        "normal_count": negative,

        "fraud_rate": safe_divide(
            positive,
            count
        ),

        "fraud_amount": amt[
            y == 1
        ].sum(),

        "mean_fraud_amount": safe_divide(
            amt[y == 1].sum(),
            positive
        )
    }


# ==================================================
# 8. 定义模型分组评价函数
# ==================================================

def evaluate_group(
    scheme,
    group_name,
    model_name,
    mask
):

    y = y_true[mask]

    scores = model_predictions[
        model_name
    ][mask]

    amt = amount[mask]

    threshold = model_thresholds[
        model_name
    ]

    count = len(y)

    positive = int(np.sum(y == 1))
    negative = int(np.sum(y == 0))

    # AP和ROC-AUC
    # 只有同时存在正负样本时才计算
    if positive > 0 and negative > 0:

        ap = average_precision_score(
            y, scores
        )

        roc_auc = roc_auc_score(
            y, scores
        )

    else:

        ap = np.nan
        roc_auc = np.nan

    # 使用统一的全局业务阈值
    pred = scores >= threshold

    tp = int(np.sum(
        (y == 1) & pred
    ))

    fp = int(np.sum(
        (y == 0) & pred
    ))

    fn = int(np.sum(
        (y == 1) & ~pred
    ))

    tn = int(np.sum(
        (y == 0) & ~pred
    ))

    precision = safe_divide(
        tp, tp + fp
    )

    recall = safe_divide(
        tp, tp + fn
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    fpr = safe_divide(
        fp, fp + tn
    )

    accuracy = safe_divide(
        tp + tn,
        count
    )

    # 金额召回率
    total_fraud_amount = amt[
        y == 1
    ].sum()

    detected_fraud_amount = amt[
        (y == 1) & pred
    ].sum()

    amount_recall = safe_divide(
        detected_fraud_amount,
        total_fraud_amount
    )

    # 当前分组欺诈率
    fraud_rate = safe_divide(
        positive,
        count
    )

    # AP相对于随机排序参考水平的倍数
    ap_lift = safe_divide(
        ap,
        fraud_rate
    )

    return {

        "scheme": scheme,

        "group": group_name,

        "model": model_name,

        "threshold": threshold,

        "transaction_count": count,

        "fraud_count": positive,

        "fraud_rate": fraud_rate,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "fpr": fpr,

        "ap": ap,

        "ap_lift": ap_lift,

        "roc_auc": roc_auc,

        "amount_recall": amount_recall,

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "tn": tn
    }


# ==================================================
# 9. 依次分析六种代理实体
# ==================================================

risk_results = []

model_results = []

for scheme, columns in ENTITY_SCHEMES.items():

    print("=" * 80)

    print("当前实体方案：", scheme)

    print("组合字段：", columns)

    print("=" * 80)

    train_entity = build_entity(
        train, columns
    )

    val_entity = build_entity(
        val, columns
    )

    groups, support = build_history_groups(
        train_entity,
        val_entity
    )

    # 每个模型的五个分组覆盖整个验证集
    assert sum(
        np.sum(groups == group_name)
        for group_name in GROUPS
    ) == len(val)

    for group_name in GROUPS:

        mask = groups == group_name

        # 分组风险统计
        risk_result = analyze_group(
            scheme,
            group_name,
            mask
        )

        risk_results.append(
            risk_result
        )

        # 分组模型评价
        for model_name in model_predictions:

            model_result = evaluate_group(
                scheme,
                group_name,
                model_name,
                mask
            )

            model_results.append(
                model_result
            )

    print("当前实体方案评价完成")


# ==================================================
# 10. 保存全部结果
# ==================================================

risk_report = pd.DataFrame(
    risk_results
)

model_report = pd.DataFrame(
    model_results
)

risk_report.to_csv(
    BASE_DIR / "proxy_entity_risk_report.csv",
    index=False
)

model_report.to_csv(
    BASE_DIR / "proxy_entity_model_report.csv",
    index=False
)


# ==================================================
# 11. 输出重点代理实体风险分布
# ==================================================

for scheme in ["E1", "E4", "E6"]:

    print("=" * 100)

    print(
        scheme,
        "不同历史长度下的欺诈情况"
    )

    print("=" * 100)

    subset = risk_report[
        risk_report["scheme"] == scheme
    ]

    print(
        subset[[
            "group",
            "transaction_count",
            "transaction_rate",
            "fraud_count",
            "fraud_rate",
            "mean_fraud_amount"
        ]]
        .round(6)
        .to_string(index=False)
    )


# ==================================================
# 12. 输出分组模型对比
# ==================================================

for scheme in ["E1", "E4", "E6"]:

    for group_name in GROUPS:

        print("=" * 110)

        print(
            "实体方案：", scheme,
            "| 分组：", group_name
        )

        print("=" * 110)

        subset = model_report[
            (model_report["scheme"] == scheme)
            & (model_report["group"] == group_name)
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
                "ap_lift",
                "roc_auc",
                "amount_recall"
            ]]
            .round(6)
            .to_string(index=False)
        )


# ==================================================
# 13. 重点对比冷启动和头部实体
# ==================================================

focus = model_report[
    model_report["scheme"].isin(
        ["E1", "E4", "E6"]
    )
    & model_report["group"].isin(
        ["cold_start", "head"]
    )
]

ap_comparison = focus.pivot(
    index=["scheme", "model"],
    columns="group",
    values="ap"
).reset_index()

ap_comparison["ap_gap_head_minus_cold"] = (
    ap_comparison["head"]
    - ap_comparison["cold_start"]
)

print("=" * 100)

print("冷启动实体与头部实体AP对比")

print("=" * 100)

print(
    ap_comparison
    .round(6)
    .to_string(index=False)
)

ap_comparison.to_csv(
    BASE_DIR / "cold_start_ap_comparison.csv",
    index=False
)


# ==================================================
# 14. 实验完成
# ==================================================

print("=" * 60)

print("V9.2 冷启动与长尾效应分析完成")

print("代理实体方案数量：", len(ENTITY_SCHEMES))

print("参与评价模型数量：", len(model_predictions))

print("没有重新训练模型")

print("没有单独优化各分组阈值")

print("测试集未参与实验")

print("原始数据未被修改")

print("全部实验报告已保存")

print("=" * 60)