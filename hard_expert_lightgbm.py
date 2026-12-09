import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import average_precision_score

from hard_oof_tree_models import load_data

from hard_expert_freeze import (
    load_validation,
    budget_threshold,
    classification_metrics
)

BASE = Path(__file__).resolve().parent
SEED = 42

EXPERIMENTS = {
    "RANDOM_LGB": ("random", False),
    "HARD_LGB": ("hard", False),
    "HARD_WEIGHT_LGB": ("hard", True)
}


# 1. 加载训练数据及验证集

def prepare_data():
    train, numeric, categorical, cat_cols = load_data()

    previous = pd.read_parquet(
        BASE / "hard_expert_lora_val_scores.parquet"
    )

    raw_val = pd.read_parquet(
        BASE / "val_split.parquet"
    ).set_index("TransactionID")

    assert raw_val.index.is_unique
    assert previous.index.is_unique
    assert len(raw_val) == len(previous) == 118108

    raw_val = raw_val.loc[previous.index]

    train_ids = pd.Index(train["TransactionID"])

    assert train_ids.is_unique
    assert train_ids.intersection(raw_val.index).empty

    for col in ["isFraud", "TransactionDT", "TransactionAmt"]:
        assert np.array_equal(
            previous[col].to_numpy(),
            raw_val[col].to_numpy()
        )

    # 使用完整原始训练集的无标签类别词表
    vocab = {
        col: pd.unique(categorical[col])
        for col in cat_cols
    }

    val_numeric = raw_val[list(numeric.columns)].astype(
        np.float32
    ).replace([np.inf, -np.inf], np.nan)

    val_categorical = pd.DataFrame({
        col: pd.Categorical(
            ("v:" + raw_val[col].astype("string"))
            .fillna("__MISSING__"),
            categories=vocab[col]
        )
        for col in cat_cols
    }, index=raw_val.index)

    x_val = pd.concat(
        [val_numeric, val_categorical], axis=1
    )

    # 复用上一节的业务阈值与评价逻辑
    val_data = {
        "val_data": raw_val,
        "val_rows": np.arange(len(raw_val)),
        "labels": raw_val["isFraud"].to_numpy(),
        "amount": raw_val["TransactionAmt"].to_numpy(),
        "fit_mask": (
            previous["fusion_split"] == "development"
        ).to_numpy(),
        "check_mask": (
            previous["fusion_split"] == "check"
        ).to_numpy()
    }

    val = load_validation(val_data)

    print("训练数据与验证集隔离：通过")
    print("输入特征数量：", x_val.shape[1])

    return (
        train, numeric, categorical, cat_cols,
        vocab, x_val, val, previous
    )


# 2. 加载4000笔专家训练样本

def build_training_set(
    train, numeric, categorical,
    cat_cols, vocab, dataset_type, weighted
):
    sample = pd.read_parquet(
        BASE / f"{dataset_type}_expert_train_4000.parquet"
    )

    assert len(sample) == 4000
    assert sample.index.is_unique
    assert sample["isFraud"].sum() == 1000
    assert sample["allowed_for_expert_training"].all()

    rows = pd.Index(
        train["TransactionID"]
    ).get_indexer(sample.index)

    assert (rows >= 0).all()

    num = numeric.iloc[rows]

    cat = pd.DataFrame({
        col: pd.Categorical(
            categorical[col].iloc[rows],
            categories=vocab[col]
        )
        for col in cat_cols
    }, index=num.index)

    x = pd.concat([num, cat], axis=1)

    y = train.iloc[rows]["isFraud"].to_numpy()

    assert np.array_equal(
        y, sample["isFraud"].to_numpy()
    )

    weights = np.ones(len(sample), dtype=np.float64)

    if weighted:
        positive = y == 1

        extreme = positive & (
            sample["miss_count"].to_numpy() == 4
        )

        weights[extreme] = 2.0
        weights[positive] /= weights[positive].mean()

    return x, y, weights


# 3. 训练LightGBM专家

def train_expert(name, dataset_type, weighted,
                 train, numeric, categorical,
                 cat_cols, vocab, x_val):

    start = time.time()

    x, y, weights = build_training_set(
        train, numeric, categorical,
        cat_cols, vocab, dataset_type, weighted
    )

    assert list(x.columns) == list(x_val.columns)

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=40,
        reg_alpha=1.0,
        reg_lambda=5.0,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=10,
        verbosity=-1
    )

    model.fit(
        x, y,
        sample_weight=weights,
        categorical_feature=cat_cols
    )

    train_score = model.predict_proba(x)[:, 1]
    val_score = model.predict_proba(x_val)[:, 1]

    assert np.isfinite(val_score).all()

    model_path = BASE / f"{name}_model.txt"
    model.booster_.save_model(str(model_path))

    restored = lgb.Booster(
        model_file=str(model_path)
    )

    restored_score = restored.predict(x_val)

    gap = np.max(
        np.abs(restored_score - val_score)
    )

    assert gap < 1e-8

    summary = {
        "model": name,
        "dataset_type": dataset_type,
        "weighted": weighted,
        "train_count": len(x),
        "train_ap": average_precision_score(y, train_score),
        "max_score_gap": gap,
        "seconds": time.time() - start
    }

    print("\n当前模型：", name)
    print("训练样本：", len(x))
    print("训练集AP：", summary["train_ap"])
    print("重新加载检查：通过")

    return restored_score, summary


# 4. 统一评价所有专家

def evaluate_all(val, scores):
    y = val["y"]
    amount = val["amount"]
    base = val["base_alert"]

    residual_dev = val["dev"] & ~base

    reports = []
    thresholds = []

    for name, score in scores.items():

        threshold = budget_threshold(
            y[residual_dev],
            score[residual_dev],
            val["remaining_budget"]
        )

        extra = ~base & (score >= threshold)
        final = base | extra

        thresholds.append({
            "model": name,
            "base_threshold": val["base_threshold"],
            "expert_threshold": threshold
        })

        for split in ["dev", "check"]:
            mask = val[split]
            residual = mask & ~base
            hard = residual & val["hard4"]

            result = classification_metrics(
                y[mask], final[mask], amount[mask]
            )

            extra_tp = int(
                (mask & (y == 1) & extra).sum()
            )

            extra_fp = int(
                (mask & (y == 0) & extra).sum()
            )

            recovered = int((hard & extra).sum())

            result.update({
                "model": name,
                "split": split,
                "residual_ap": average_precision_score(
                    y[residual], score[residual]
                ),
                "extra_tp": extra_tp,
                "extra_fp": extra_fp,
                "hard4_count": int(hard.sum()),
                "hard4_recovered": recovered,
                "hard4_recovery_rate": (
                    recovered / max(hard.sum(), 1)
                )
            })

            if split == "dev":
                assert result["fpr"] <= 0.01 + 1e-12

            reports.append(result)

    for name, pred in [
        ("SOFT_BEST_ORIGINAL", val["original_alert"]),
        ("SOFT_BEST_STAGE1", base)
    ]:
        for split in ["dev", "check"]:
            mask = val[split]

            result = classification_metrics(
                y[mask], pred[mask], amount[mask]
            )

            result.update({
                "model": name,
                "split": split
            })

            reports.append(result)

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "hard_expert_lightgbm_comparison.csv",
        index=False
    )

    pd.DataFrame(thresholds).to_csv(
        BASE / "hard_expert_lightgbm_thresholds.csv",
        index=False
    )

    columns = [
        "model", "recall", "precision", "fpr",
        "f1", "amount_recall", "tp", "fp",
        "residual_ap", "extra_tp", "extra_fp",
        "hard4_recovered", "hard4_recovery_rate"
    ]

    for split in ["dev", "check"]:
        print("\n" + "=" * 100)
        print("评价区间：", split)

        print(
            report.loc[report["split"] == split, columns]
            .round(6).to_string(index=False)
        )

    # 仅依据开发集选择专家
    candidates = report[
        (report["split"] == "dev")
        & report["model"].isin(EXPERIMENTS)
    ]

    selected = candidates.sort_values(
        ["recall", "residual_ap", "amount_recall"],
        ascending=False
    ).iloc[0]["model"]

    print("\n最佳LightGBM专家：", selected)

    return report


# 5. 主程序

def main():
    start = time.time()

    (
        train, numeric, categorical, cat_cols,
        vocab, x_val, val, previous
    ) = prepare_data()

    scores = {}
    summaries = []

    # 读取已经训练完成的7个Transformer专家
    for name in [
        "RANDOM_FREEZE",
        "HARD_FREEZE",
        "HARD_WEIGHT_FREEZE",
        "RANDOM_LORA",
        "HARD_LORA",
        "RANDOM_FT",
        "HARD_FT"
    ]:
        scores[name] = previous[name].to_numpy(
            dtype=np.float64
        )

    # 复用原模型二次筛选对照
    for name, source in [
        ("SOFT_RESCAN", "SOFT_BEST"),
        ("GNN_RESCAN", "HET_T3_WINDOW"),
        ("GEN_FT_RESCAN", "GEN_FT")
    ]:
        scores[name] = previous[source].to_numpy(
            dtype=np.float64
        )

    # 训练3组LightGBM专家
    for name, (dataset_type, weighted) in EXPERIMENTS.items():

        score, summary = train_expert(
            name, dataset_type, weighted,
            train, numeric, categorical,
            cat_cols, vocab, x_val
        )

        scores[name] = score
        previous[name] = score
        summaries.append(summary)

    report = evaluate_all(val, scores)

    # 汇总开发集与后半段验证集泛化结果
    generalization = report[
        report["model"].isin(EXPERIMENTS)
    ].pivot(
        index="model",
        columns="split",
        values="residual_ap"
    ).reset_index()

    generalization["ap_gap"] = (
        generalization["dev"] - generalization["check"]
    )

    generalization.to_csv(
        BASE / "hard_expert_lightgbm_generalization.csv",
        index=False
    )

    previous.to_parquet(
        BASE / "hard_expert_lightgbm_val_scores.parquet"
    )

    pd.DataFrame(summaries).to_csv(
        BASE / "hard_expert_lightgbm_training_summary.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("LightGBM困难样本专家训练汇总")
    print(pd.DataFrame(summaries).round(6).to_string(index=False))

    print("\n泛化能力分析")
    print(generalization.round(6).to_string(index=False))

    print("\n每组监督训练样本：4000")
    print("每组欺诈样本：1000")
    print("训练与验证集严格隔离")
    print("未使用独立测试集")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部实验结果保存完成")


if __name__ == "__main__":
    main()