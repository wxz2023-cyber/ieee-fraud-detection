from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score
from gnn_mlp_baseline import find_thresholds

BASE_DIR = Path(__file__).resolve().parent

BASE_MODEL = "SOFT_BEST"

# 核心困难样本筛选模型
CORE_MODELS = [
    "LGB",
    "CAT_D",
    "HET_T3_WINDOW",
    "GEN_FT",
    "GEN_FREEZE",
    "MULTI_MEAN"
]

# 扩展筛选模型：用于检验结论是否稳健
EXPANDED_MODELS = CORE_MODELS + [
    "MLP_B",
    "SAGE_E1",
    "HET_MEAN",
    "HET_T5_WEIGHT",
    "TR_SELF",
    "TR_E1",
    "TR_E1_W3",
    "GEN_FT_W3",
    "MULTI_GATE",
    "MULTI_PRE_MEAN",
    "MULTI_PRE_GATE"
]

ALL_MODELS = EXPANDED_MODELS + [
    "SOFT_BEST",
    "FUSE_GNN",
    "FUSE_CONTROL"
]


# ==================================================
# 1. 加载验证集预测结果
# ==================================================

def load_data():
    df = pd.read_parquet(
        BASE_DIR / "transformer_multiscale_val_scores.parquet"
    )

    assert df.index.is_unique
    assert len(df) == 118108

    raw = pd.read_parquet(
        BASE_DIR / "val_split.parquet",
        columns=[
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "isFraud"
        ]
    ).set_index("TransactionID")

    assert raw.index.is_unique
    assert len(raw) == len(df)
    assert df.index.difference(raw.index).empty

    raw = raw.loc[df.index]

    for col in ["TransactionDT", "TransactionAmt", "isFraud"]:
        assert np.array_equal(
            df[col].to_numpy(),
            raw[col].to_numpy()
        ), col

    y = df["isFraud"].to_numpy(dtype=np.int64)
    amount = df["TransactionAmt"].to_numpy(dtype=np.float64)

    dev = (df["fusion_split"] == "development").to_numpy()
    check = (df["fusion_split"] == "check").to_numpy()

    assert np.all(dev ^ check)
    assert dev.sum() == 59054
    assert check.sum() == 59054
    assert y[dev].sum() == 2550
    assert y[check].sum() == 2061

    times = df["TransactionDT"].to_numpy()
    assert times[dev].max() < times[check].min()

    for name in ALL_MODELS:
        score = df[name].to_numpy()
        assert np.isfinite(score).all(), name
        assert ((score >= 0) & (score <= 1)).all(), name

    print("=" * 70)
    print("验证集数据加载完成")
    print("较早验证集：", dev.sum())
    print("较晚验证集：", check.sum())
    print("核心模型数量：", len(CORE_MODELS))
    print("扩展模型数量：", len(EXPANDED_MODELS))
    print("交易ID、标签、时间一致性检查：通过")

    return df, y, amount, dev, check


# ==================================================
# 2. 仅使用较早验证集确定阈值
# ==================================================

def build_predictions(df, y, dev):
    predictions = {}
    thresholds = []

    for name in ALL_MODELS:
        scores = df[name].to_numpy(dtype=np.float64)

        threshold = find_thresholds(
            y[dev], scores[dev]
        )["fpr1"]

        pred = scores >= threshold
        predictions[name] = pred

        normal = dev & (y == 0)
        fraud = dev & (y == 1)

        fpr = pred[normal].mean()
        recall = pred[fraud].mean()

        assert fpr <= 0.01 + 1e-12

        thresholds.append({
            "model": name,
            "threshold": threshold,
            "dev_fpr": fpr,
            "dev_recall": recall
        })

    report = pd.DataFrame(thresholds)

    report.to_csv(
        BASE_DIR / "hard_mining_thresholds.csv",
        index=False
    )

    print("\n各模型开发集分类阈值：")
    print(report.round(6).to_string(index=False))

    return predictions


# ==================================================
# 3. 统计每笔交易被多少模型漏报
# ==================================================

def calculate_miss_count(predictions, models):
    matrix = np.column_stack([
        predictions[name] for name in models
    ])

    miss_count = (~matrix).sum(axis=1)

    assert np.all(miss_count >= 0)
    assert np.all(miss_count <= len(models))

    return miss_count


# ==================================================
# 4. 分析困难样本数量及金额
# ==================================================

def analyze_difficulty(y, amount, splits, panels):
    results = []

    for split_name, split in splits.items():
        fraud = split & (y == 1)
        total_fraud = fraud.sum()
        total_amount = amount[fraud].sum()

        for panel_name, models, count in panels:
            for k in range(len(models) + 1):
                mask = fraud & (count == k)

                results.append({
                    "split": split_name,
                    "panel": panel_name,
                    "miss_count": k,
                    "fraud_count": int(mask.sum()),
                    "fraud_ratio": mask.sum() / total_fraud,
                    "fraud_amount": amount[mask].sum(),
                    "amount_ratio": amount[mask].sum() / total_amount
                })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "hard_difficulty_distribution.csv",
        index=False
    )

    print("\n" + "=" * 100)
    print("欺诈样本困难程度分布")
    print(report.round(6).to_string(index=False))

    return report


# ==================================================
# 5. 分析不同困难等级
# ==================================================

def analyze_hard_sets(y, amount, splits, count, base_pred):
    results = []

    definitions = {
        "miss_at_least_3": count >= 3,
        "miss_at_least_4": count >= 4,
        "miss_at_least_5": count >= 5,
        "all_6_missed": count == 6,
        "base_missed": ~base_pred,
        "all_6_and_base_missed": (
            (count == 6) & ~base_pred
        )
    }

    for split_name, split in splits.items():
        fraud = split & (y == 1)
        normal = split & (y == 0)

        for name, condition in definitions.items():
            positive = fraud & condition
            negative = normal & condition

            n_pos = positive.sum()
            n_neg = negative.sum()

            results.append({
                "split": split_name,
                "hard_definition": name,
                "fraud_count": int(n_pos),
                "normal_count": int(n_neg),
                "fraud_share": n_pos / fraud.sum(),
                "fraud_rate_in_subset": (
                    n_pos / (n_pos + n_neg)
                    if n_pos + n_neg else np.nan
                ),
                "fraud_amount": amount[positive].sum(),
                "amount_share": (
                    amount[positive].sum() / amount[fraud].sum()
                )
            })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "hard_sample_summary.csv",
        index=False
    )

    print("\n" + "=" * 100)
    print("困难样本集合统计")
    print(report.round(6).to_string(index=False))

    return report


# ==================================================
# 6. 分析各模型互补识别能力
# ==================================================

def analyze_complementarity(df, y, amount, splits, predictions):
    results = []
    base = predictions[BASE_MODEL]

    for split_name, split in splits.items():
        fraud = split & (y == 1)
        normal = split & (y == 0)

        base_tp = int((fraud & base).sum())
        base_fp = int((normal & base).sum())

        missed = fraud & ~base
        residual = split & ~base

        # 在1%整体FPR约束下的剩余误报预算
        fp_budget = int(np.floor(normal.sum() * 0.01))
        remaining_budget = fp_budget - base_fp

        for name in ALL_MODELS:
            if name == BASE_MODEL:
                continue

            pred = predictions[name]

            both = fraud & base & pred
            base_only = fraud & base & ~pred

            extra_tp = fraud & ~base & pred
            extra_fp = normal & ~base & pred

            missed_both = fraud & ~base & ~pred

            assert (
                both.sum()
                + base_only.sum()
                + extra_tp.sum()
                + missed_both.sum()
                == fraud.sum()
            )

            union_tp = base_tp + extra_tp.sum()
            union_fp = base_fp + extra_fp.sum()

            residual_y = y[residual]
            residual_scores = df[name].to_numpy()[residual]

            residual_ap = average_precision_score(
                residual_y,
                residual_scores
            )

            results.append({
                "split": split_name,
                "model": name,
                "both_detected": int(both.sum()),
                "base_only": int(base_only.sum()),
                "extra_tp": int(extra_tp.sum()),
                "extra_fp": int(extra_fp.sum()),
                "both_missed": int(missed_both.sum()),
                "recovery_rate": extra_tp.sum() / max(missed.sum(), 1),
                "residual_ap": residual_ap,
                "extra_amount_share": (
                    amount[extra_tp].sum() / amount[fraud].sum()
                ),
                "union_recall": union_tp / fraud.sum(),
                "union_fpr": union_fp / normal.sum(),
                "remaining_fp_budget": remaining_budget,
                "within_fp_budget": (
                    union_fp <= fp_budget
                )
            })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "transformer_complementarity.csv",
        index=False
    )

    print("\n" + "=" * 110)
    print("各模型对SOFT_BEST的互补性分析")

    for split_name in splits:
        subset = report[report["split"] == split_name]

        print("\n数据集：", split_name)

        print(
            subset.sort_values("extra_tp", ascending=False)
            .round(6)
            .to_string(index=False)
        )

    return report


# ==================================================
# 7. 分析困难样本所属交易群体
# ==================================================

def analyze_groups(df, y, amount, splits, count):
    support = df["E6_train_support"].to_numpy()
    valid = df["E6_valid"].to_numpy(dtype=bool)

    node_ids = np.load(
        BASE_DIR / "gnn_node_transaction_ids.npy"
    )

    lengths = np.load(
        BASE_DIR / "transformer_history_lengths.npy"
    )

    node_index = pd.Index(node_ids)
    assert node_index.is_unique

    positions = node_index.get_indexer(df.index)
    assert (positions >= 0).all()

    assert lengths.shape == (len(node_ids), 3)

    e1_length = lengths[positions, 0]
    e4_length = lengths[positions, 1]
    e6_length = lengths[positions, 2]

    groups = {
        "all": np.ones(len(df), dtype=bool),
        "cold_start": valid & (support == 0),
        "cold_no_E6_past": (
            valid & (support == 0) & (e6_length == 0)
        ),
        "cold_seen_in_val": (
            valid & (support == 0) & (e6_length > 0)
        ),
        "long_tail": valid & (support >= 1) & (support <= 4),
        "medium": valid & (support >= 5) & (support <= 19),
        "head": valid & (support >= 20),
        "missing": ~valid,
        "E1_no_history": e1_length == 0,
        "E6_no_history": e6_length == 0,
        "E6_has_history": e6_length > 0
    }

    results = []

    for split_name, split in splits.items():
        for group_name, group in groups.items():
            mask = split & group
            fraud = mask & (y == 1)

            if fraud.sum() == 0:
                continue

            hard4 = fraud & (count >= 4)
            hard6 = fraud & (count == 6)

            total_amount = amount[fraud].sum()

            results.append({
                "split": split_name,
                "group": group_name,
                "transaction_count": int(mask.sum()),
                "fraud_count": int(fraud.sum()),
                "miss_at_least_4": int(hard4.sum()),
                "all_6_missed": int(hard6.sum()),
                "hard4_ratio": hard4.sum() / fraud.sum(),
                "hard6_ratio": hard6.sum() / fraud.sum(),
                "hard6_amount_ratio": (
                    amount[hard6].sum() / total_amount
                    if total_amount > 0 else np.nan
                )
            })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "hard_sample_group_report.csv",
        index=False
    )

    print("\n" + "=" * 100)
    print("困难样本群体分析")
    print(report.round(6).to_string(index=False))

    return e1_length, e4_length, e6_length


# ==================================================
# 8. 保存诊断数据，禁止用于专家训练
# ==================================================

def save_diagnostic_data(
    df, y, core_count, expanded_count,
    predictions, history_lengths
):
    columns = [
        "TransactionDT",
        "TransactionAmt",
        "isFraud",
        "E6_train_support",
        "E6_valid",
        "fusion_split"
    ]

    output = df[columns].copy()

    output["core_miss_count"] = core_count
    output["expanded_miss_count"] = expanded_count

    output["hardness"] = core_count / len(CORE_MODELS)

    output["hard_fraud_4"] = (
        (y == 1) & (core_count >= 4)
    )

    output["hard_fraud_5"] = (
        (y == 1) & (core_count >= 5)
    )

    output["hard_fraud_6"] = (
        (y == 1) & (core_count == 6)
    )

    output["base_missed_fraud"] = (
        (y == 1) & ~predictions[BASE_MODEL]
    )

    output["all_6_and_base_missed"] = (
        output["hard_fraud_6"]
        & output["base_missed_fraud"]
    )

    output["expanded_all_missed_fraud"] = (
        (y == 1)
        & (expanded_count == len(EXPANDED_MODELS))
    )

    for relation, length in zip(
        ["E1", "E4", "E6"], history_lengths
    ):
        output[f"{relation}_history_length"] = length

    for name in ALL_MODELS:
        output[f"alert_{name}"] = predictions[name]
        output[f"score_{name}"] = df[name]

    # 明确标记：验证集诊断文件不能用于专家训练
    output["allowed_for_expert_training"] = False

    for split_name in ["development", "check"]:
        subset = output[
            output["fusion_split"] == split_name
        ]

        subset.to_parquet(
            BASE_DIR / f"hard_diagnostic_{split_name}.parquet"
        )

        hard = subset[subset["hard_fraud_6"]]

        hard.to_csv(
            BASE_DIR / f"hard_all6_{split_name}.csv"
        )

    assert not output["allowed_for_expert_training"].any()

    print("\n困难样本诊断文件保存成功")
    print("全部样本均标记为禁止用于专家训练")


# ==================================================
# 9. 主程序
# ==================================================

def main():
    df, y, amount, dev, check = load_data()

    splits = {
        "development": dev,
        "check": check
    }

    predictions = build_predictions(df, y, dev)

    core_count = calculate_miss_count(
        predictions, CORE_MODELS
    )

    expanded_count = calculate_miss_count(
        predictions, EXPANDED_MODELS
    )

    panels = [
        ("core_6", CORE_MODELS, core_count),
        ("expanded_17", EXPANDED_MODELS, expanded_count)
    ]

    analyze_difficulty(y, amount, splits, panels)

    analyze_hard_sets(
        y, amount, splits, core_count,
        predictions[BASE_MODEL]
    )

    analyze_complementarity(
        df, y, amount, splits, predictions
    )

    lengths = analyze_groups(
        df, y, amount, splits, core_count
    )

    save_diagnostic_data(
        df, y, core_count, expanded_count,
        predictions, lengths
    )

    # 最终汇总
    fraud = check & (y == 1)
    normal = check & (y == 0)
    base = predictions[BASE_MODEL]

    base_tp = (fraud & base).sum()
    base_fp = (normal & base).sum()

    budget = int(np.floor(normal.sum() * 0.01))

    print("\n" + "=" * 70)
    print("Transformer最终困难样本分析完成")
    print("=" * 70)

    print("后半段验证集真实欺诈：", fraud.sum())
    print("SOFT_BEST正确识别：", base_tp)
    print("SOFT_BEST漏报：", (fraud & ~base).sum())

    print("至少4个模型漏报：", (fraud & (core_count >= 4)).sum())
    print("至少5个模型漏报：", (fraud & (core_count >= 5)).sum())
    print("全部6个模型漏报：", (fraud & (core_count == 6)).sum())

    print(
        "全部6个模型及SOFT_BEST共同漏报：",
        (fraud & (core_count == 6) & ~base).sum()
    )

    print(
        "全部17个扩展模型共同漏报：",
        (fraud & (expanded_count == len(EXPANDED_MODELS))).sum()
    )

    print("当前误报数量：", base_fp)
    print("允许最大误报数量：", budget)
    print("剩余误报预算：", budget - base_fp)

    print("所有阈值仅由较早验证集确定")
    print("较晚验证集仅用于诊断评价")
    print("本次没有训练任何模型")
    print("没有构建困难训练集")
    print("测试集未参与实验")
    print("原始数据未被修改")
    print("全部分析结果已保存")


if __name__ == "__main__":
    main()