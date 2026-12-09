import json
from pathlib import Path

import numpy as np
import pandas as pd

from gnn_mlp_baseline import (
    evaluate,
    find_thresholds,
    build_summary
)


BASE_DIR = Path(__file__).resolve().parent

BASE_MODEL = "SOFT_BEST"

WEIGHTS = [
    0.0, 0.05, 0.10, 0.15,
    0.20, 0.30, 0.40, 0.50
]

GNN_MODELS = [
    "SAGE_E1",
    "SAGE_ALL",
    "HET_MEAN",
    "HET_ATTN",
    "HET_T1_K5",
    "HET_T2_FINE",
    "HET_T3_WINDOW",
    "HET_T4_DROP",
    "HET_T5_WEIGHT",
    "HET_T6_ATTN_WINDOW"
]

CONTROL_MODELS = [
    "MLP_A",
    "MLP_B",
    "SAGE_SELF"
]

META_COLS = [
    "isFraud",
    "TransactionAmt",
    "TransactionDT",
    "E6_train_support",
    "E6_valid",
    "fusion_split"
]


# ==================================================
# 1. 读取已有模型预测结果
# ==================================================

def load_data():

    data = pd.read_parquet(
        BASE_DIR / "gnn_tuning_val_scores.parquet"
    )

    assert data.index.is_unique
    assert len(data) == 118108

    data.index.name = "TransactionID"

    raw_val = pd.read_parquet(
        BASE_DIR / "val_split.parquet",
        columns=[
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "isFraud"
        ]
    ).set_index("TransactionID")

    assert raw_val.index.is_unique
    assert len(raw_val) == len(data)

    assert raw_val.index.difference(
        data.index
    ).empty

    raw_val = raw_val.loc[data.index]

    for col in [
        "isFraud",
        "TransactionDT",
        "TransactionAmt"
    ]:

        assert np.array_equal(
            raw_val[col].to_numpy(),
            data[col].to_numpy()
        )

    y = data["isFraud"].to_numpy(dtype="int8")

    amount = data[
        "TransactionAmt"
    ].to_numpy(dtype="float64")

    assert np.isin(y, [0, 1]).all()
    assert y.sum() == 4611

    assert np.isfinite(amount).all()
    assert (amount >= 0).all()

    dev_mask = (
        data["fusion_split"] == "development"
    ).to_numpy()

    check_mask = (
        data["fusion_split"] == "check"
    ).to_numpy()

    assert np.all(dev_mask ^ check_mask)

    assert (
        data.loc[dev_mask, "TransactionDT"].max()
        <
        data.loc[check_mask, "TransactionDT"].min()
    )

    assert dev_mask.sum() == 59054
    assert check_mask.sum() == 59054

    scores = {}

    for name in (
        ["LGB", "CAT_D", BASE_MODEL]
        + CONTROL_MODELS
        + GNN_MODELS
    ):

        score = data[name].to_numpy(
            dtype="float64"
        )

        assert np.isfinite(score).all()
        assert ((score >= 0) & (score <= 1)).all()

        scores[name] = score

    # 验证传统融合模型权重
    expected_soft = (
        0.6 * scores["LGB"]
        + 0.4 * scores["CAT_D"]
    )

    assert np.allclose(
        expected_soft,
        scores[BASE_MODEL],
        atol=1e-7,
        rtol=0
    )

    print("验证集数量：", len(data))
    print("验证集欺诈数量：", y.sum())

    print("开发集数量：", dev_mask.sum())
    print("开发集欺诈数量：", y[dev_mask].sum())

    print("后半段数量：", check_mask.sum())
    print("后半段欺诈数量：", y[check_mask].sum())

    print("已有模型数量：", len(scores))
    print("传统融合分数检查通过")

    return data, y, amount, dev_mask, check_mask, scores


# ==================================================
# 2. 构建历史信息分组
# ==================================================

def build_groups(data):

    graph_features = pd.read_parquet(
        BASE_DIR / "gnn_val_graph_features.parquet"
    ).set_index("TransactionID")

    assert graph_features.index.is_unique
    assert len(graph_features) == len(data)

    assert graph_features.index.difference(
        data.index
    ).empty

    graph_features = graph_features.loc[
        data.index
    ]

    assert np.array_equal(
        graph_features["TransactionDT"].to_numpy(),
        data["TransactionDT"].to_numpy()
    )

    support = data[
        "E6_train_support"
    ].to_numpy()

    valid = data[
        "E6_valid"
    ].to_numpy(dtype=bool)

    graph_valid = graph_features[
        "E6_valid"
    ].to_numpy(dtype=bool)

    assert np.array_equal(
        valid,
        graph_valid
    )

    graph_support = graph_features[
        "E6_train_support"
    ].to_numpy()

    assert np.array_equal(
        support[valid],
        graph_support[valid]
    )

    past = graph_features[
        "E6_past_count"
    ].to_numpy()

    cold = valid & (support == 0)

    long_tail = (
        valid
        & (support >= 1)
        & (support <= 4)
    )

    medium = (
        valid
        & (support >= 5)
        & (support <= 19)
    )

    head = valid & (support >= 20)

    missing = ~valid

    real_cold = cold & (past == 0)

    seen_in_val = cold & (past > 0)

    assert cold.sum() == 12367
    assert long_tail.sum() == 16113
    assert real_cold.sum() == 8612
    assert seen_in_val.sum() == 3755

    assert (
        cold.sum()
        + long_tail.sum()
        + medium.sum()
        + head.sum()
        + missing.sum()
        == len(data)
    )

    return {
        "all": np.ones(len(data), dtype=bool),
        "cold_start": cold,
        "cold_no_E6_past": real_cold,
        "cold_seen_in_val": seen_in_val,
        "long_tail": long_tail,
        "medium": medium,
        "head": head,
        "missing": missing
    }


# ==================================================
# 3. 安全除法
# ==================================================

def safe_divide(a, b):

    return a / b if b > 0 else np.nan


# ==================================================
# 4. 计算两个模型的互补性
# ==================================================

def analyze_pair(
    y,
    amount,
    base_pred,
    other_pred
):

    positive = y == 1
    negative = y == 0

    # 两个模型共同识别的欺诈交易
    both = (
        positive
        & base_pred
        & other_pred
    )

    # 仅传统模型识别的欺诈交易
    base_only = (
        positive
        & base_pred
        & ~other_pred
    )

    # 仅其他模型识别的欺诈交易
    other_only = (
        positive
        & ~base_pred
        & other_pred
    )

    # 两个模型都遗漏的欺诈交易
    neither = (
        positive
        & ~base_pred
        & ~other_pred
    )

    union_pred = base_pred | other_pred

    # 因增加第二个模型而新增的正常交易误报
    extra_fp = (
        negative
        & ~base_pred
        & other_pred
    )

    assert (
        both.sum()
        + base_only.sum()
        + other_only.sum()
        + neither.sum()
        == positive.sum()
    )

    union_tp = (
        positive & union_pred
    ).sum()

    union_fp = (
        negative & union_pred
    ).sum()

    base_tp = (
        positive & base_pred
    ).sum()

    base_fp = (
        negative & base_pred
    ).sum()

    assert union_tp == (
        base_tp + other_only.sum()
    )

    assert union_fp == (
        base_fp + extra_fp.sum()
    )

    return {

        "transaction_count": len(y),

        "fraud_count": int(positive.sum()),

        "both_tp": int(both.sum()),

        "base_only_tp": int(base_only.sum()),

        "other_only_tp": int(other_only.sum()),

        "neither_tp": int(neither.sum()),

        "extra_fp": int(extra_fp.sum()),

        "base_recall": safe_divide(
            base_tp,
            positive.sum()
        ),

        "base_fpr": safe_divide(
            base_fp,
            negative.sum()
        ),

        "recovery_rate": safe_divide(
            other_only.sum(),
            (positive & ~base_pred).sum()
        ),

        "union_recall": safe_divide(
            union_tp,
            positive.sum()
        ),

        "union_fpr": safe_divide(
            union_fp,
            negative.sum()
        ),

        "union_precision": safe_divide(
            union_tp,
            union_tp + union_fp
        ),

        "extra_fraud_amount": float(
            amount[other_only].sum()
        ),

        "extra_amount_recall": safe_divide(
            amount[other_only].sum(),
            amount[positive].sum()
        ),

        "union_amount_recall": safe_divide(
            amount[
                positive & union_pred
            ].sum(),
            amount[positive].sum()
        )
    }


# ==================================================
# 5. 对所有候选模型进行互补性分析
# ==================================================

def analyze_complementarity(
    y,
    amount,
    scores,
    dev_mask,
    check_mask,
    groups
):

    # 所有模型的阈值只使用开发集确定
    thresholds = {

        name: find_thresholds(
            y[dev_mask],
            score[dev_mask]
        )["fpr1"]

        for name, score in scores.items()
    }

    base_pred = (
        scores[BASE_MODEL]
        >= thresholds[BASE_MODEL]
    )

    results = []

    for model in GNN_MODELS + CONTROL_MODELS:

        other_pred = (
            scores[model] >= thresholds[model]
        )

        for split_name, split_mask in [

            ("development", dev_mask),
            ("check", check_mask)
        ]:

            for group, group_mask in groups.items():

                mask = split_mask & group_mask

                if not mask.any():
                    continue

                result = analyze_pair(
                    y[mask],
                    amount[mask],
                    base_pred[mask],
                    other_pred[mask]
                )

                result.update({

                    "model": model,

                    "split": split_name,

                    "group": group,

                    "base_threshold": (
                        thresholds[BASE_MODEL]
                    ),

                    "other_threshold": (
                        thresholds[model]
                    )
                })

                results.append(result)

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "gnn_complementarity.csv",
        index=False
    )

    for group in [
        "all",
        "cold_start",
        "cold_no_E6_past",
        "cold_seen_in_val",
        "long_tail"
    ]:

        subset = report[
            (report["split"] == "check")
            & (report["group"] == group)
        ]

        print("=" * 110)
        print("后半段验证集互补性分析：", group)
        print("=" * 110)

        print(
            subset[[
                "model",
                "both_tp",
                "base_only_tp",
                "other_only_tp",
                "extra_fp",
                "recovery_rate",
                "union_recall",
                "union_fpr",
                "extra_amount_recall"
            ]]
            .sort_values(
                "other_only_tp",
                ascending=False
            )
            .round(6)
            .to_string(index=False)
        )

    return report


# ==================================================
# 6. 定义软融合公式
# ==================================================

def blend_scores(base, other, weight):

    assert 0 <= weight <= 1

    return (
        (1 - weight) * base
        + weight * other
    )


# ==================================================
# 7. 仅使用开发集搜索融合权重
# ==================================================

def search_fusion(
    y,
    amount,
    scores,
    dev_mask
):

    results = []

    for family, models in [

        ("gnn", GNN_MODELS),

        ("control", CONTROL_MODELS)
    ]:

        for model in models:

            for weight in WEIGHTS:

                combined = blend_scores(
                    scores[BASE_MODEL][dev_mask],
                    scores[model][dev_mask],
                    weight
                )

                threshold = find_thresholds(
                    y[dev_mask],
                    combined
                )["fpr1"]

                result = evaluate(
                    y[dev_mask],
                    combined,
                    amount[dev_mask],
                    threshold
                )

                assert result["fpr"] <= 0.01 + 1e-12

                result.update({

                    "family": family,

                    "candidate": model,

                    "base_weight": 1 - weight,

                    "candidate_weight": weight
                })

                results.append(result)

    report = pd.DataFrame(results)

    report = report.sort_values(

        [
            "recall",
            "ap",
            "fpr",
            "candidate_weight",
            "candidate"
        ],

        ascending=[
            False,
            False,
            True,
            True,
            True
        ]
    )

    report.to_csv(
        BASE_DIR / "gnn_fusion_search.csv",
        index=False
    )

    print("=" * 110)
    print("开发集融合权重搜索前20名")
    print("=" * 110)

    print(
        report[[
            "family",
            "candidate",
            "base_weight",
            "candidate_weight",
            "ap",
            "recall",
            "fpr",
            "amount_recall"
        ]]
        .head(20)
        .round(6)
        .to_string(index=False)
    )

    return report


# ==================================================
# 8. 根据开发集选择最终融合模型
# ==================================================

def select_fusion_models(search_report):

    gnn = search_report[
        search_report["family"] == "gnn"
    ]

    gnn_positive = gnn[
        gnn["candidate_weight"] > 0
    ]

    control = search_report[
        search_report["family"] == "control"
    ]

    selected = {

        "FUSE_GNN": gnn.iloc[0],

        "FUSE_GNN_POS": gnn_positive.iloc[0],

        "FUSE_CONTROL": control.iloc[0]
    }

    results = []

    for name, row in selected.items():

        results.append({

            "model": name,

            "base_model": BASE_MODEL,

            "candidate": row["candidate"],

            "base_weight": float(
                row["base_weight"]
            ),

            "candidate_weight": float(
                row["candidate_weight"]
            ),

            "dev_threshold": float(
                row["threshold"]
            ),

            "dev_ap": float(row["ap"]),

            "dev_recall": float(row["recall"]),

            "dev_fpr": float(row["fpr"])
        })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "gnn_fusion_selected.csv",
        index=False
    )

    print("=" * 100)
    print("开发集选出的最终融合模型")
    print("=" * 100)

    print(
        report.round(6).to_string(index=False)
    )

    # 保存可用于未来测试集推理的配置
    config = []

    for item in results:

        item = dict(item)

        if not np.isfinite(
            item["dev_threshold"]
        ):

            # null表示不产生任何告警
            item["dev_threshold"] = None

        config.append(item)

    with open(
        BASE_DIR / "gnn_fusion_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    return report


# ==================================================
# 9. 生成最终融合预测分数
# ==================================================

def generate_fusion_scores(
    scores,
    selected_report,
    y,
    dev_mask
):

    for _, row in selected_report.iterrows():

        name = row["model"]

        candidate = row["candidate"]

        weight = float(
            row["candidate_weight"]
        )

        scores[name] = blend_scores(
            scores[BASE_MODEL],
            scores[candidate],
            weight
        )

        assert np.isfinite(
            scores[name]
        ).all()

        if weight == 0:

            assert np.array_equal(
                scores[name],
                scores[BASE_MODEL]
            )

        # 验证融合配置与权重搜索一致
        threshold = find_thresholds(
            y[dev_mask],
            scores[name][dev_mask]
        )["fpr1"]

        assert threshold == row["dev_threshold"]

    return scores


# ==================================================
# 10. 统一评价所有模型
# ==================================================

def evaluate_all_models(
    y,
    amount,
    scores,
    dev_mask,
    check_mask,
    groups
):

    full_results = []
    check_results = []
    group_results = []
    dev_results = []
    threshold_results = []

    for name, score in scores.items():

        # ------------------------------------------
        # 10.1 开发集确定阈值
        # ------------------------------------------

        dev_thresholds = find_thresholds(
            y[dev_mask],
            score[dev_mask]
        )

        result = evaluate(
            y[dev_mask],
            score[dev_mask],
            amount[dev_mask],
            dev_thresholds["fpr1"]
        )

        result["model"] = name

        dev_results.append(result)

        # ------------------------------------------
        # 10.2 后半段固定阈值评价
        # ------------------------------------------

        for strategy, threshold in (
            dev_thresholds.items()
        ):

            result = evaluate(
                y[check_mask],
                score[check_mask],
                amount[check_mask],
                threshold
            )

            result.update({
                "model": name,
                "strategy": strategy
            })

            check_results.append(result)

            threshold_results.append({
                "model": name,
                "strategy": strategy,
                "threshold": threshold
            })

        # ------------------------------------------
        # 10.3 完整验证集探索性评价
        # ------------------------------------------

        full_thresholds = find_thresholds(
            y,
            score
        )

        for strategy, threshold in (
            full_thresholds.items()
        ):

            result = evaluate(
                y,
                score,
                amount,
                threshold
            )

            result.update({
                "model": name,
                "strategy": strategy
            })

            full_results.append(result)

        # ------------------------------------------
        # 10.4 群体固定阈值评价
        # ------------------------------------------

        for group, group_mask in groups.items():

            mask = group_mask & check_mask

            if not mask.any():
                continue

            result = evaluate(
                y[mask],
                score[mask],
                amount[mask],
                dev_thresholds["fpr1"]
            )

            result.update({

                "model": name,

                "group": group,

                "transaction_count": int(
                    mask.sum()
                ),

                "fraud_count": int(
                    y[mask].sum()
                )
            })

            group_results.append(result)

    full_report = pd.DataFrame(full_results)

    check_report = pd.DataFrame(check_results)

    group_report = pd.DataFrame(group_results)

    dev_report = pd.DataFrame(dev_results)

    full_summary = build_summary(full_report)

    check_summary = build_summary(check_report)

    reports = {

        "gnn_final_development.csv":
            dev_report,

        "gnn_final_full_comparison.csv":
            full_report,

        "gnn_final_temporal_comparison.csv":
            check_report,

        "gnn_final_full_summary.csv":
            full_summary,

        "gnn_final_temporal_summary.csv":
            check_summary,

        "gnn_final_group_comparison.csv":
            group_report,

        "gnn_final_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(
            BASE_DIR / filename,
            index=False
        )

    # ----------------------------------------------
    # 10.5 完整验证集排行榜
    # ----------------------------------------------

    print("=" * 110)
    print("完整验证集探索性排行榜")
    print("=" * 110)

    print(
        full_summary[[
            "model",
            "ap",
            "roc_auc",
            "max_f1_f1",
            "p80_recall",
            "fpr1_recall",
            "fpr1_amount_recall"
        ]]
        .sort_values(
            "fpr1_recall",
            ascending=False
        )
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 10.6 后半段固定阈值排行榜
    # ----------------------------------------------

    check_fpr = check_report[
        check_report["strategy"] == "fpr1"
    ]

    print("=" * 110)
    print("后半段验证集固定阈值评价")
    print("=" * 110)

    print(
        check_fpr[[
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

    # ----------------------------------------------
    # 10.7 融合模型相对于传统基准的变化
    # ----------------------------------------------

    base_result = check_fpr[
        check_fpr["model"] == BASE_MODEL
    ].iloc[0]

    delta_results = []

    for name in [
        "FUSE_GNN",
        "FUSE_GNN_POS",
        "FUSE_CONTROL"
    ]:

        row = check_fpr[
            check_fpr["model"] == name
        ].iloc[0]

        delta_results.append({

            "model": name,

            "delta_ap": (
                row["ap"] - base_result["ap"]
            ),

            "delta_recall": (
                row["recall"] - base_result["recall"]
            ),

            "delta_f1": (
                row["f1"] - base_result["f1"]
            ),

            "delta_fpr": (
                row["fpr"] - base_result["fpr"]
            ),

            "delta_amount_recall": (
                row["amount_recall"]
                - base_result["amount_recall"]
            ),

            "delta_tp": int(
                row["tp"] - base_result["tp"]
            ),

            "delta_fp": int(
                row["fp"] - base_result["fp"]
            ),

            "satisfy_fpr_limit": bool(
                row["fpr"] <= 0.01
            )
        })

    delta_report = pd.DataFrame(delta_results)

    delta_report.to_csv(
        BASE_DIR / "gnn_fusion_improvement.csv",
        index=False
    )

    print("=" * 110)
    print("融合模型相对SOFT_BEST的改善")
    print("=" * 110)

    print(
        delta_report
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 10.8 输出主要群体结果
    # ----------------------------------------------

    focus_models = [

        BASE_MODEL,

        "HET_MEAN",

        "HET_T5_WEIGHT",

        "HET_T3_WINDOW",

        "HET_ATTN",

        "FUSE_GNN",

        "FUSE_GNN_POS",

        "FUSE_CONTROL"
    ]

    for group in [
        "cold_start",
        "cold_no_E6_past",
        "cold_seen_in_val",
        "long_tail"
    ]:

        subset = group_report[

            (group_report["group"] == group)

            & group_report["model"].isin(
                focus_models
            )
        ]

        print("=" * 110)
        print("后半段验证集群体评价：", group)
        print("=" * 110)

        print(
            subset[[
                "model",
                "ap",
                "precision",
                "recall",
                "f1",
                "fpr",
                "amount_recall",
                "tp",
                "fp"
            ]]
            .round(6)
            .to_string(index=False)
        )

    return delta_report


# ==================================================
# 11. 主程序
# ==================================================

def main():

    (
        data,
        y,
        amount,
        dev_mask,
        check_mask,
        scores

    ) = load_data()

    groups = build_groups(data)

    # ----------------------------------------------
    # 11.1 搜索融合配置
    # ----------------------------------------------

    search_report = search_fusion(
        y,
        amount,
        scores,
        dev_mask
    )

    # 先确定模型和权重
    selected_report = select_fusion_models(
        search_report
    )

    # ----------------------------------------------
    # 11.2 互补性分析
    # ----------------------------------------------

    analyze_complementarity(
        y,
        amount,
        scores,
        dev_mask,
        check_mask,
        groups
    )

    # ----------------------------------------------
    # 11.3 生成融合结果
    # ----------------------------------------------

    scores = generate_fusion_scores(
        scores,
        selected_report,
        y,
        dev_mask
    )

    # ----------------------------------------------
    # 11.4 最终统一评价
    # ----------------------------------------------

    evaluate_all_models(
        y,
        amount,
        scores,
        dev_mask,
        check_mask,
        groups
    )

    # ----------------------------------------------
    # 11.5 保存逐笔交易预测结果
    # ----------------------------------------------

    output = data[META_COLS].copy()

    for name, score in scores.items():

        output[name] = score

    output.to_parquet(
        BASE_DIR / "gnn_final_val_scores.parquet"
    )

    print("=" * 70)
    print("GNN阶段最终研究全部完成")
    print("=" * 70)

    print(
        "GNN候选模型数量：",
        len(GNN_MODELS)
    )

    print(
        "无图对照模型数量：",
        len(CONTROL_MODELS)
    )

    print(
        "融合权重搜索实验数量：",
        len(search_report)
    )

    print(
        "最终评价模型数量：",
        len(scores)
    )

    print("没有重新训练任何模型")
    print("融合权重仅使用开发集搜索")
    print("后半段验证集采用固定阈值")
    print("测试集未参与实验")
    print("原始数据未被修改")
    print("全部结果已保存")

    print("=" * 70)


if __name__ == "__main__":

    main()