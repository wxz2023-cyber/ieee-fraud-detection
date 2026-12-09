from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SEED = 42

SCORE_COLUMNS = [
    "OOF_LGB_RAW",
    "OOF_CAT_RAW",
    "OOF_GNN",
    "OOF_TRANSFORMER"
]

THRESHOLD_COLUMNS = [
    "threshold_LGB",
    "threshold_CAT",
    "threshold_GNN",
    "threshold_TRANSFORMER"
]


# 1. 加载数据并补充缺失字段
def load_data():
    fraud = pd.read_parquet(
        BASE / "longtail_fraud_clusters.parquet"
    )

    original = pd.read_parquet(
        BASE / "hard_expert_train_4000.parquet"
    )

    oof = pd.read_parquet(
        BASE / "hard_oof_transformer_scores.parquet"
    )

    assert fraud.index.is_unique
    assert original.index.is_unique
    assert oof.index.is_unique

    assert len(fraud) == 8305
    assert len(original) == 4000
    assert original["isFraud"].sum() == 1000
    assert (fraud["isFraud"] == 1).all()

    assert fraud.index.difference(oof.index).empty
    assert original.index.difference(oof.index).empty

    assert fraud["allowed_for_expert_training"].all()
    assert original["allowed_for_expert_training"].all()

    for frame in [fraud, original]:
        aligned = oof.loc[frame.index]

        for col in ["isFraud", "TransactionDT", "fold"]:
            assert np.array_equal(
                frame[col].to_numpy(),
                aligned[col].to_numpy()
            )

        assert np.array_equal(
            frame["miss_count"].to_numpy(),
            aligned["four_model_miss_count"].to_numpy()
        )

    # 修复：重新计算困难程度与边界评分
    scores = oof[SCORE_COLUMNS].to_numpy(dtype=np.float64)

    thresholds = oof[THRESHOLD_COLUMNS].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(scores).all()
    assert np.isfinite(thresholds).all()
    assert (thresholds > 0).all()

    oof["hardness"] = oof["four_model_miss_count"] / 4
    oof["boundary_score"] = (scores / thresholds).max(axis=1)

    fraud["hardness"] = oof.loc[fraud.index, "hardness"]
    fraud["boundary_score"] = oof.loc[
        fraud.index, "boundary_score"
    ]

    # 验证重新计算的字段与原训练集一致
    for col in ["hardness", "boundary_score"]:
        assert np.allclose(
            original[col].to_numpy(),
            oof.loc[original.index, col].to_numpy()
        ), col

    assert fraud["cluster"].nunique() == 16

    print("数据来源检查：通过")
    print("hardness字段修复：通过")
    print("boundary_score字段修复：通过")
    print("欺诈候选数量：", len(fraud))
    print("聚类数量：", fraud["cluster"].nunique())

    return fraud, original


# 2. 容量约束下的均衡名额分配
def balanced_quotas(counts, total, rng):
    counts = counts.sort_index().astype(int)
    assert total <= counts.sum()

    quotas = pd.Series(0, index=counts.index, dtype=int)
    priority = rng.permutation(counts.index.to_numpy())

    for _ in range(total):
        available = quotas.index[quotas < counts]

        assert len(available) > 0

        minimum = quotas.loc[available].min()

        candidates = set(
            available[quotas.loc[available] == minimum]
        )

        chosen = next(
            c for c in priority if c in candidates
        )

        quotas.loc[chosen] += 1

    assert quotas.sum() == total
    assert (quotas <= counts).all()

    return quotas


# 3. 构建均衡抽样训练集
def build_balanced_dataset(fraud, original):
    rng = np.random.default_rng(SEED)

    original_fraud = original[original["isFraud"] == 1]
    original_normal = original[original["isFraud"] == 0]

    quotas = original_fraud.groupby(
        ["fold", "miss_count"]
    ).size()

    selected = []

    for (fold, miss_count), total in quotas.items():
        pool = fraud[
            (fraud["fold"] == fold)
            & (fraud["miss_count"] == miss_count)
        ]

        counts = pool.groupby("cluster").size()

        cluster_quotas = balanced_quotas(
            counts, int(total), rng
        )

        print(
            f"Fold {fold} | "
            f"Miss {miss_count} | "
            f"抽样数量 {total}"
        )

        for cluster, quota in cluster_quotas.items():
            if quota == 0:
                continue

            candidates = pool[
                pool["cluster"] == cluster
            ].sort_index()

            ids = rng.choice(
                candidates.index.to_numpy(),
                size=int(quota),
                replace=False
            )

            part = candidates.loc[ids].copy()

            part["sample_type"] = (
                "extreme_fraud"
                if miss_count == 4
                else "difficult_fraud"
            )

            selected.append(part)

    new_fraud = pd.concat(selected)

    # 检查字段是否完整
    missing_columns = original.columns.difference(
        new_fraud.columns
    )

    assert missing_columns.empty, (
        f"仍然存在缺失字段：{missing_columns.tolist()}"
    )

    new_fraud = new_fraud[original.columns]

    output = pd.concat([
        new_fraud,
        original_normal
    ]).sort_values(["TransactionDT"])

    assert len(output) == 4000
    assert output.index.is_unique
    assert output["isFraud"].sum() == 1000
    assert output["allowed_for_expert_training"].all()

    positive = output["isFraud"] == 1

    assert (positive & (output["miss_count"] == 4)).sum() == 600
    assert (positive & (output["miss_count"] == 3)).sum() == 400

    # 时间折、类别、困难等级数量完全匹配
    pd.testing.assert_series_equal(
        original.groupby(
            ["fold", "isFraud", "miss_count"]
        ).size(),
        output.groupby(
            ["fold", "isFraud", "miss_count"]
        ).size()
    )

    # 正常样本及其字段内容完全一致
    pd.testing.assert_frame_equal(
        original_normal.sort_index(),
        output[output["isFraud"] == 0].sort_index(),
        check_dtype=False
    )

    return output


# 4. 计算欺诈模式分布指标
def distribution_metrics(counts):
    values = counts.to_numpy(dtype=float)
    probabilities = values / values.sum()
    positive = probabilities > 0

    entropy = -np.sum(
        probabilities[positive]
        * np.log(probabilities[positive])
    )

    return {
        "covered_clusters": int(positive.sum()),
        "min_cluster_count": int(values.min()),
        "max_cluster_count": int(values.max()),
        "entropy": float(entropy),
        "normalized_entropy": float(
            entropy / np.log(len(values))
        ),
        "effective_clusters": float(np.exp(entropy))
    }


# 5. 比较抽样前后的分布
def compare_datasets(fraud, original, balanced):
    report = fraud.groupby("cluster").agg(
        fraud_count=("isFraud", "size"),
        hard_count=("hard_fraud", "sum")
    )

    report["hard_rate"] = (
        report["hard_count"] / report["fraud_count"]
    )

    for name, dataset in [
        ("HARD", original),
        ("CLUSTER", balanced)
    ]:
        ids = dataset[dataset["isFraud"] == 1].index
        selected = fraud.loc[ids]

        report[f"{name}_count"] = (
            selected.groupby("cluster").size()
            .reindex(report.index, fill_value=0)
        )

        extreme = selected[selected["miss_count"] == 4]

        report[f"{name}_extreme_count"] = (
            extreme.groupby("cluster").size()
            .reindex(report.index, fill_value=0)
        )

    report["sample_change"] = (
        report["CLUSTER_count"] - report["HARD_count"]
    )

    report = report.sort_values(
        "fraud_count", ascending=False
    )

    report.to_csv(
        BASE / "longtail_balanced_cluster_report.csv"
    )

    print("\n各欺诈模式抽样数量：")
    print(report.round(6).to_string())

    summary = []

    for name in ["HARD", "CLUSTER"]:
        metrics = distribution_metrics(
            report[f"{name}_count"]
        )
        metrics["dataset"] = name
        summary.append(metrics)

    summary = pd.DataFrame(summary)

    summary.to_csv(
        BASE / "longtail_balanced_summary.csv",
        index=False
    )

    print("\n聚类覆盖与均衡程度：")
    print(summary.round(6).to_string(index=False))

    rare = report.nsmallest(4, "fraud_count")

    print("\n四个最低频率的欺诈模式：")

    print(rare[[
        "fraud_count",
        "hard_rate",
        "HARD_count",
        "CLUSTER_count"
    ]].round(6).to_string())


# 6. 主程序
def main():
    fraud, original = load_data()

    balanced = build_balanced_dataset(
        fraud, original
    )

    compare_datasets(
        fraud, original, balanced
    )

    balanced.to_parquet(
        BASE / "cluster_expert_train_4000.parquet"
    )

    print("\n" + "=" * 65)
    print("欺诈模式均衡抽样完成")
    print("总训练样本：", len(balanced))
    print("欺诈样本：", balanced["isFraud"].sum())
    print("正常样本：", (balanced["isFraud"] == 0).sum())

    print("\n各时间折类别分布：")
    print(pd.crosstab(
        balanced["fold"], balanced["isFraud"]
    ))

    print("缺失字段修复：通过")
    print("时间折及困难等级数量匹配：通过")
    print("正常训练样本完全一致：通过")
    print("无重复抽样：通过")
    print("未使用验证集及测试集进行抽样")
    print("本次未训练任何分类模型")
    print("所有结果保存完成")


if __name__ == "__main__":
    main()