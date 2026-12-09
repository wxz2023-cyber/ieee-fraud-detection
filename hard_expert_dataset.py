import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SEED = 42

MODELS = ["LGB", "CAT", "GNN", "TRANSFORMER"]

SCORE_COLUMNS = [
    "OOF_LGB_RAW",
    "OOF_CAT_RAW",
    "OOF_GNN",
    "OOF_TRANSFORMER"
]

ALERT_COLUMNS = [f"alert_{m}" for m in MODELS]
THRESHOLD_COLUMNS = [f"threshold_{m}" for m in MODELS]


# ==========================================
# 1. 加载折外预测并检查数据隔离
# ==========================================

def load_data():
    df = pd.read_parquet(
        BASE / "hard_oof_transformer_scores.parquet"
    )

    raw = pd.read_parquet(
        BASE / "train_split.parquet",
        columns=[
            "TransactionID", "TransactionDT",
            "TransactionAmt", "isFraud"
        ]
    ).sort_values(
        ["TransactionDT", "TransactionID"]
    ).set_index("TransactionID")

    folds = json.loads(
        (BASE / "hard_oof_fold_plan.json").read_text()
    )

    assert df.index.is_unique
    assert raw.index.is_unique
    assert len(raw) == 354324
    assert len(df) == 212595
    assert df["isFraud"].sum() == 8305
    assert df["allowed_for_expert_training"].all()
    assert df.index.difference(raw.index).empty

    aligned = raw.loc[df.index]

    for col in ["TransactionDT", "TransactionAmt", "isFraud"]:
        assert np.array_equal(
            df[col].to_numpy(),
            aligned[col].to_numpy()
        ), col

    for fold in folds:
        fid = fold["fold"]
        b, c = fold["oof_start"], fold["oof_end"]

        expected_ids = raw.iloc[b:c].index
        actual_ids = df[df["fold"] == fid].index

        assert np.array_equal(actual_ids, expected_ids)

        assert (
            fold["cal_time_max"] < fold["oof_time_min"]
        )

    scores = df[SCORE_COLUMNS].to_numpy(dtype=np.float64)
    thresholds = df[THRESHOLD_COLUMNS].to_numpy(dtype=np.float64)

    assert np.isfinite(scores).all()
    assert np.isfinite(thresholds).all()
    assert (thresholds > 0).all()

    alerts = scores >= thresholds

    assert np.array_equal(
        alerts,
        df[ALERT_COLUMNS].to_numpy(dtype=bool)
    )

    df["miss_count"] = (~alerts).sum(axis=1)

    assert np.array_equal(
        df["miss_count"].to_numpy(),
        df["four_model_miss_count"].to_numpy()
    )

    # 接近任一模型分类阈值的程度
    df["boundary_score"] = (
        scores / thresholds
    ).max(axis=1)

    df["hardness"] = df["miss_count"] / 4

    print("训练集来源检查：通过")
    print("时序折归属检查：通过")
    print("折外预测数量：", len(df))
    print("折外欺诈数量：", df["isFraud"].sum())

    return df


# ==========================================
# 2. 构建四类候选样本池
# ==========================================

def build_pools(df):
    fraud = df["isFraud"] == 1
    normal = df["isFraud"] == 0

    extreme_fraud = df[
        fraud & (df["miss_count"] == 4)
    ]

    difficult_fraud = df[
        fraud & (df["miss_count"] == 3)
    ]

    # 四个模型均未告警的正常交易
    residual_normal = df[
        normal & (df["miss_count"] == 4)
    ]

    # 每个时间折分别选择最接近阈值的前10%
    hard_normal_parts = []

    for fid, part in residual_normal.groupby("fold"):
        n = max(1, int(len(part) * 0.10))

        selected = part.sort_values(
            "boundary_score",
            ascending=False,
            kind="stable"
        ).head(n)

        hard_normal_parts.append(selected)

    hard_normal = pd.concat(hard_normal_parts)

    ordinary_normal = residual_normal.loc[
        ~residual_normal.index.isin(hard_normal.index)
    ]

    pools = {
        "extreme_fraud": extreme_fraud,
        "difficult_fraud": difficult_fraud,
        "hard_normal": hard_normal,
        "ordinary_normal": ordinary_normal
    }

    assert len(extreme_fraud) == 3670
    assert len(difficult_fraud) == 787
    assert len(residual_normal) == 198345

    all_ids = pd.Index(np.concatenate([
        part.index.to_numpy()
        for part in pools.values()
    ]))

    assert all_ids.is_unique

    print("\n候选样本池：")

    for name, pool in pools.items():
        print(name, ":", len(pool))

    return pools


# ==========================================
# 3. 按照时间折比例进行无放回抽样
# ==========================================

def stratified_sample(pool, n, rng):
    assert 0 < n <= len(pool)

    counts = pool.groupby("fold").size().sort_index()

    expected = counts / counts.sum() * n
    quotas = np.floor(expected).astype(int)

    remaining = n - int(quotas.sum())

    # 最大余数法分配剩余抽样名额
    remainder = (expected - quotas).sort_values(
        ascending=False, kind="stable"
    )

    for fid in remainder.index[:remaining]:
        quotas.loc[fid] += 1

    assert quotas.sum() == n
    assert (quotas <= counts).all()

    parts = []

    for fid, quota in quotas.items():
        candidates = pool[pool["fold"] == fid]

        ids = rng.choice(
            candidates.index.to_numpy(),
            size=int(quota),
            replace=False
        )

        parts.append(candidates.loc[ids])

    result = pd.concat(parts)

    assert len(result) == n
    assert result.index.is_unique

    return result


# ==========================================
# 4. 构建4000笔困难样本训练集
# ==========================================

def build_hard_dataset(pools):
    rng = np.random.default_rng(SEED)

    quotas = {
        "extreme_fraud": 600,
        "difficult_fraud": 400,
        "hard_normal": 2000,
        "ordinary_normal": 1000
    }

    parts = []

    for name, n in quotas.items():
        sample = stratified_sample(
            pools[name], n, rng
        ).copy()

        sample["sample_type"] = name
        parts.append(sample)

    dataset = pd.concat(parts)

    assert dataset.index.is_unique
    assert len(dataset) == 4000
    assert dataset["isFraud"].sum() == 1000

    return dataset.sort_values("TransactionDT")


# ==========================================
# 5. 构建相同规模的随机抽样对照组
# ==========================================

def build_random_dataset(df, hard_dataset):
    rng = np.random.default_rng(SEED + 1)

    # 严格匹配困难组的时间折和类别数量
    quotas = hard_dataset.groupby(
        ["fold", "isFraud"]
    ).size()

    parts = []

    for (fid, label), n in quotas.items():
        candidates = df[
            (df["fold"] == fid)
            & (df["isFraud"] == label)
        ]

        # 正常交易来自相同的未告警候选范围
        if label == 0:
            candidates = candidates[
                candidates["miss_count"] == 4
            ]

        ids = rng.choice(
            candidates.index.to_numpy(),
            size=int(n),
            replace=False
        )

        part = candidates.loc[ids].copy()

        part["sample_type"] = (
            "random_fraud" if label == 1
            else "random_normal"
        )

        parts.append(part)

    dataset = pd.concat(parts)

    assert len(dataset) == 4000
    assert dataset.index.is_unique
    assert dataset["isFraud"].sum() == 1000

    pd.testing.assert_series_equal(
        dataset.groupby(["fold", "isFraud"]).size(),
        quotas
    )

    return dataset.sort_values("TransactionDT")


# ==========================================
# 6. 保存样本名单及统计报告
# ==========================================

def save_dataset(dataset, name):
    columns = [
        "TransactionDT",
        "TransactionAmt",
        "isFraud",
        "fold",
        "miss_count",
        "hardness",
        "boundary_score",
        "sample_type",
        "allowed_for_expert_training"
    ]

    output = dataset[columns].copy()

    assert output["allowed_for_expert_training"].all()

    output.to_parquet(
        BASE / f"{name}.parquet"
    )

    report = output.groupby(
        ["fold", "sample_type", "isFraud"]
    ).agg(
        sample_count=("isFraud", "size"),
        mean_miss_count=("miss_count", "mean"),
        mean_amount=("TransactionAmt", "mean"),
        mean_boundary_score=("boundary_score", "mean"),
        time_min=("TransactionDT", "min"),
        time_max=("TransactionDT", "max")
    ).reset_index()

    report.to_csv(
        BASE / f"{name}_report.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print(name)
    print(report.round(6).to_string(index=False))

    print("\n样本总数：", len(output))
    print("欺诈样本：", output["isFraud"].sum())
    print("正常样本：", (output["isFraud"] == 0).sum())
    print("欺诈比例：", output["isFraud"].mean())

    print("\n各时间折类别分布：")
    print(pd.crosstab(output["fold"], output["isFraud"]))


# ==========================================
# 7. 主程序
# ==========================================

def main():
    df = load_data()

    pools = build_pools(df)

    hard_dataset = build_hard_dataset(pools)

    random_dataset = build_random_dataset(
        df, hard_dataset
    )

    save_dataset(
        hard_dataset, "hard_expert_train_4000"
    )

    save_dataset(
        random_dataset, "random_expert_train_4000"
    )

    summary = pd.DataFrame([
        {
            "dataset": name,
            "total": len(dataset),
            "fraud": int(dataset["isFraud"].sum()),
            "normal": int((dataset["isFraud"] == 0).sum()),
            "all_4_missed_fraud": int((
                (dataset["isFraud"] == 1)
                & (dataset["miss_count"] == 4)
            ).sum()),
            "mean_fraud_hardness": dataset.loc[
                dataset["isFraud"] == 1, "hardness"
            ].mean()
        }

        for name, dataset in [
            ("HARD_4000", hard_dataset),
            ("RANDOM_4000", random_dataset)
        ]
    ])

    summary.to_csv(
        BASE / "hard_expert_dataset_summary.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("困难样本专项训练集构建完成")
    print(summary.round(6).to_string(index=False))

    overlap = hard_dataset.index.intersection(
        random_dataset.index
    )

    print("\n两个对照训练集重叠数量：", len(overlap))

    print("各训练集内部无重复样本：通过")
    print("各时间折类别数量匹配：通过")
    print("全部样本来自原始训练集：通过")
    print("未读取原始验证集")
    print("未读取独立测试集")
    print("本次没有训练任何模型")
    print("困难样本数据集已保存")


if __name__ == "__main__":
    main()