import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

from gnn_mlp_baseline import (
    load_data,
    set_seed,
    evaluate,
    find_thresholds,
    build_groups,
    build_summary
)

from gnn_sage_baseline import (
    train_one_epoch,
    predict
)

from gnn_heterogeneous_attention import (
    FraudHeterogeneousGNN,
    check_attention
)


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
MAX_EPOCHS = 30
PATIENCE = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

BROAD_RELATIONS = {
    "Card2",
    "Address",
    "P_Email",
    "R_Email",
    "Device"
}


# ==================================================
# 1. 定义实验配置
# ==================================================

EXPERIMENTS = {

    "HET_T1_K5": {
        "mode": "mean",
        "relations": "all",
        "k": 5,
        "window_hours": None,
        "dropout": 0.15,
        "pos_weight": 1.0
    },

    "HET_T2_FINE": {
        "mode": "mean",
        "relations": ["E1", "E4", "E6"],
        "k": 20,
        "window_hours": None,
        "dropout": 0.15,
        "pos_weight": 1.0
    },

    "HET_T3_WINDOW": {
        "mode": "mean",
        "relations": "all",
        "k": 20,
        "window_hours": 24,
        "dropout": 0.15,
        "pos_weight": 1.0
    },

    "HET_T4_DROP": {
        "mode": "mean",
        "relations": "all",
        "k": 20,
        "window_hours": None,
        "dropout": 0.30,
        "pos_weight": 1.0
    },

    "HET_T5_WEIGHT": {
        "mode": "mean",
        "relations": "all",
        "k": 20,
        "window_hours": None,
        "dropout": 0.15,
        "pos_weight": 3.0
    },

    "HET_T6_ATTN_WINDOW": {
        "mode": "attention",
        "relations": "all",
        "k": 20,
        "window_hours": 24,
        "dropout": 0.15,
        "pos_weight": 1.0
    }
}


# ==================================================
# 2. 构建不同实验的邻居张量
# ==================================================

def prepare_neighbors(data, experiment):

    all_relations = data["metadata"]["relations"]

    full_neighbors = data["neighbors"]

    device = full_neighbors.device

    times = data["times"]

    if experiment["relations"] == "all":

        selected_relations = list(all_relations)

    else:

        selected_relations = experiment["relations"]

    indices = [
        all_relations.index(name)
        for name in selected_relations
    ]

    k = experiment["k"]

    assert 0 < k <= full_neighbors.shape[2]

    index_tensor = torch.tensor(
        indices,
        dtype=torch.long,
        device=device
    )

    # 选择关系及最近K个邻居
    neighbors = full_neighbors.index_select(
        1,
        index_tensor
    )[:, :, :k].contiguous()

    # 构造独立张量，不修改原始邻居数据
    neighbors = neighbors.clone()

    before_count = int(
        (neighbors >= 0).sum().item()
    )

    window_hours = experiment["window_hours"]

    # ----------------------------------------------
    # 2.1 对宽泛关系实施时间窗口
    # ----------------------------------------------

    if window_hours is not None:

        window_seconds = window_hours * 3600

        for j, relation in enumerate(
            selected_relations
        ):

            if relation not in BROAD_RELATIONS:
                continue

            for start in range(
                0,
                len(times),
                8192
            ):

                end = min(
                    start + 8192,
                    len(times)
                )

                ids = neighbors[
                    start:end, j, :
                ]

                valid = ids >= 0

                safe_ids = ids.clamp_min(0).long()

                gaps = (
                    times[start:end, None]
                    - times[safe_ids]
                )

                assert torch.all(
                    gaps[valid] > 0
                )

                keep = (
                    valid
                    & (gaps <= window_seconds)
                )

                neighbors[
                    start:end, j, :
                ] = ids.masked_fill(
                    ~keep,
                    -1
                )

    # ----------------------------------------------
    # 2.2 检查时间顺序及采样数量
    # ----------------------------------------------

    after_count = int(
        (neighbors >= 0).sum().item()
    )

    assert after_count <= before_count

    assert neighbors.shape == (
        len(times),
        len(selected_relations),
        k
    )

    print("=" * 60)
    print("当前实验关系：", selected_relations)
    print("邻居张量维度：", tuple(neighbors.shape))
    print("时间筛选前邻居位置：", before_count)
    print("时间筛选后邻居位置：", after_count)

    removed_rate = (
        1 - after_count / before_count
        if before_count > 0
        else 0.0
    )

    print("时间窗口删除比例：", removed_rate)

    report = []

    # ----------------------------------------------
    # 2.3 统计各关系保留的历史信息
    # ----------------------------------------------

    for j, relation in enumerate(
        selected_relations
    ):

        counts = (
            neighbors[:, j, :] >= 0
        ).sum(dim=1).cpu().numpy()

        val_counts = counts[
            data["val_rows"]
        ]

        result = {
            "relation": relation,

            "mean_neighbors": float(
                counts.mean()
            ),

            "val_history_coverage": float(
                (val_counts > 0).mean()
            ),

            "val_mean_neighbors": float(
                val_counts.mean()
            )
        }

        report.append(result)

    print(
        pd.DataFrame(report)
        .round(6)
        .to_string(index=False)
    )

    return neighbors, selected_relations, report


# ==================================================
# 3. 训练单个优化模型
# ==================================================

def train_experiment(
    name,
    experiment,
    data,
    batch_size
):

    set_seed(SEED)

    device = data["x_num"].device

    (
        neighbors,
        selected_relations,
        neighbor_report

    ) = prepare_neighbors(
        data,
        experiment
    )

    # 浅复制字典，其他数据张量继续共享
    local_data = dict(data)

    local_data["neighbors"] = neighbors

    config = dict(
        data["model_config"]
    )

    config.update({

        "num_relations": len(
            selected_relations
        ),

        "mode": experiment["mode"],

        "attention_dim": 32,

        "dropout": experiment["dropout"]
    })

    model = FraudHeterogeneousGNN(
        **config
    ).to(device)

    # 等权模型不训练Query、Key和关系偏置
    if experiment["mode"] == "mean":

        for p in model.query.parameters():
            p.requires_grad_(False)

        for p in model.key.parameters():
            p.requires_grad_(False)

        model.relation_bias.requires_grad_(False)

    optimizer = torch.optim.AdamW(

        [
            p for p in model.parameters()
            if p.requires_grad
        ],

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.BCEWithLogitsLoss(

        pos_weight=torch.tensor(

            experiment["pos_weight"],

            dtype=torch.float32,

            device=device
        )
    )

    train_rows = torch.as_tensor(

        data["train_rows"],

        dtype=torch.long,

        device=device
    )

    val_rows = data["val_rows"]

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    dev_rows = val_rows[fit_mask]

    y_dev = data["labels"][dev_rows]

    trainable_parameters = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    print("=" * 70)

    print("当前训练模型：", name)

    print("实验配置：", experiment)

    print("可训练参数数量：", trainable_parameters)

    print("=" * 70)

    best_ap = -np.inf

    best_epoch = 0

    best_state = None

    bad_epochs = 0

    history = []

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    start = time.time()

    # ----------------------------------------------
    # 3.1 逐轮训练
    # ----------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        loss = train_one_epoch(

            model,

            optimizer,

            criterion,

            local_data,

            train_rows,

            batch_size
        )

        dev_scores = predict(

            model,

            local_data,

            dev_rows,

            batch_size
        )

        dev_ap = average_precision_score(

            y_dev,

            dev_scores
        )

        dev_auc = roc_auc_score(

            y_dev,

            dev_scores
        )

        improved = dev_ap > best_ap

        if improved:

            best_ap = dev_ap

            best_epoch = epoch

            bad_epochs = 0

            best_state = {

                key: value.detach().cpu().clone()

                for key, value

                in model.state_dict().items()
            }

        else:

            bad_epochs += 1

        seconds = time.time() - epoch_start

        history.append({

            "epoch": epoch,

            "train_loss": loss,

            "dev_ap": dev_ap,

            "dev_roc_auc": dev_auc,

            "seconds": seconds
        })

        print(

            f"Epoch {epoch:02d} | "

            f"Loss {loss:.6f} | "

            f"AP {dev_ap:.6f} | "

            f"ROC-AUC {dev_auc:.6f} | "

            f"{seconds:.2f}s"

            + (" | Best" if improved else "")
        )

        if bad_epochs >= PATIENCE:

            print("触发提前停止")

            break

    train_seconds = time.time() - start

    peak_memory = (

        torch.cuda.max_memory_allocated(device)
        / 1024 ** 3

        if device.type == "cuda"

        else 0.0
    )

    assert best_state is not None

    # ----------------------------------------------
    # 3.2 保存最佳模型
    # ----------------------------------------------

    model.load_state_dict(best_state)

    model_path = BASE_DIR / f"{name}_model.pt"

    torch.save({

        "model_state": best_state,

        "model_config": config,

        "experiment": experiment,

        "relation_names": selected_relations,

        "best_epoch": best_epoch,

        "best_dev_ap": float(best_ap)

    }, model_path)

    # ----------------------------------------------
    # 3.3 重新加载模型
    # ----------------------------------------------

    checkpoint = torch.load(

        model_path,

        map_location="cpu",

        weights_only=True
    )

    restored_model = FraudHeterogeneousGNN(

        **checkpoint["model_config"]

    ).to(device)

    restored_model.load_state_dict(

        checkpoint["model_state"]
    )

    old_scores = predict(

        model,

        local_data,

        dev_rows,

        batch_size
    )

    restored_scores = predict(

        restored_model,

        local_data,

        dev_rows,

        batch_size
    )

    score_gap = np.max(

        np.abs(
            old_scores - restored_scores
        )
    )

    assert score_gap < 1e-6

    assert abs(

        average_precision_score(
            y_dev,
            restored_scores
        )

        - best_ap

    ) < 1e-5

    # ----------------------------------------------
    # 3.4 预测后半段验证集
    # ----------------------------------------------

    scores = np.empty(
        len(val_rows),
        dtype="float64"
    )

    scores[fit_mask] = restored_scores

    scores[check_mask] = predict(

        restored_model,

        local_data,

        val_rows[check_mask],

        batch_size
    )

    assert np.isfinite(scores).all()

    # ----------------------------------------------
    # 3.5 保存预测及训练结果
    # ----------------------------------------------

    pd.DataFrame(history).to_csv(

        BASE_DIR / f"{name}_history.csv",

        index=False
    )

    pd.DataFrame({

        "TransactionID": data["val_data"].index,

        "isFraud": data["labels"][val_rows],

        "fraud_score": scores

    }).to_csv(

        BASE_DIR / f"{name}_predictions.csv",

        index=False
    )

    for item in neighbor_report:

        item["model"] = name

    result = {

        "model": name,

        "mode": experiment["mode"],

        "relation_count": len(
            selected_relations
        ),

        "k": experiment["k"],

        "window_hours": experiment["window_hours"],

        "dropout": experiment["dropout"],

        "pos_weight": experiment["pos_weight"],

        "best_epoch": best_epoch,

        "best_dev_ap": best_ap,

        "trainable_parameters": trainable_parameters,

        "train_seconds": train_seconds,

        "peak_memory_gb": peak_memory,

        "max_score_gap": score_gap
    }

    print("=" * 60)

    print("最佳Epoch：", best_epoch)

    print("最佳开发集AP：", best_ap)

    print("预测一致性检查：通过")

    return scores, result, neighbor_report


# ==================================================
# 4. 统一评价所有模型
# ==================================================

def evaluate_models(data, score_dict):

    y = data["labels"][
        data["val_rows"]
    ]

    amount = data["amount"]

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    groups = build_groups(data)

    dev_results = []
    full_results = []
    check_results = []
    group_results = []
    local_results = []
    threshold_results = []

    development_thresholds = {}

    # ----------------------------------------------
    # 4.1 仅在较早验证集确定阈值
    # ----------------------------------------------

    for name, scores in score_dict.items():

        assert len(scores) == len(y)

        assert np.isfinite(scores).all()

        thresholds = find_thresholds(

            y[fit_mask],

            scores[fit_mask]
        )

        development_thresholds[name] = thresholds

        result = evaluate(

            y[fit_mask],

            scores[fit_mask],

            amount[fit_mask],

            thresholds["fpr1"]
        )

        result["model"] = name

        dev_results.append(result)

        for strategy, threshold in thresholds.items():

            threshold_results.append({

                "model": name,

                "strategy": strategy,

                "threshold": threshold
            })

    # ----------------------------------------------
    # 4.2 选择当前阶段最优GNN
    # ----------------------------------------------

    dev_report = pd.DataFrame(dev_results)

    eligible_models = [

        "SAGE_E1",

        "SAGE_ALL",

        "HET_MEAN",

        "HET_ATTN"

    ] + list(EXPERIMENTS.keys())

    candidates = dev_report[

        dev_report["model"].isin(
            eligible_models
        )
    ]

    best_gnn = candidates.sort_values(

        ["recall", "ap", "amount_recall"],

        ascending=False

    ).iloc[0]["model"]

    print("=" * 70)

    print("开发集选出的最优GNN：", best_gnn)

    print("=" * 70)

    # ----------------------------------------------
    # 4.3 固定阈值评价和探索性评价
    # ----------------------------------------------

    for name, scores in score_dict.items():

        dev_thresholds = development_thresholds[name]

        full_thresholds = find_thresholds(
            y,
            scores
        )

        # 完整验证集探索性评价
        for strategy, threshold in (
            full_thresholds.items()
        ):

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

        # 后半段固定阈值评价
        for strategy, threshold in (
            dev_thresholds.items()
        ):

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

        # ------------------------------------------
        # 4.4 子群体评价
        # ------------------------------------------

        for group_name, group_mask in groups.items():

            mask = check_mask & group_mask

            if not mask.any():
                continue

            result = evaluate(

                y[mask],

                scores[mask],

                amount[mask],

                dev_thresholds["fpr1"]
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

            # 子群体相同误报约束探索性评价
            if len(np.unique(y[mask])) == 2:

                threshold = find_thresholds(

                    y[mask],

                    scores[mask]

                )["fpr1"]

                result = evaluate(

                    y[mask],

                    scores[mask],

                    amount[mask],

                    threshold
                )

                result.update({

                    "model": name,

                    "group": group_name
                })

                local_results.append(result)

    # ----------------------------------------------
    # 4.5 整理评价报告
    # ----------------------------------------------

    full_report = pd.DataFrame(full_results)

    check_report = pd.DataFrame(check_results)

    group_report = pd.DataFrame(group_results)

    local_report = pd.DataFrame(local_results)

    full_summary = build_summary(full_report)

    check_summary = build_summary(check_report)

    reports = {

        "gnn_tuning_development.csv":
            dev_report,

        "gnn_tuning_full_comparison.csv":
            full_report,

        "gnn_tuning_temporal_comparison.csv":
            check_report,

        "gnn_tuning_full_summary.csv":
            full_summary,

        "gnn_tuning_temporal_summary.csv":
            check_summary,

        "gnn_tuning_group_comparison.csv":
            group_report,

        "gnn_tuning_subgroup_fpr.csv":
            local_report,

        "gnn_tuning_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(

            BASE_DIR / filename,

            index=False
        )

    (
        BASE_DIR / "gnn_tuning_selected_model.txt"

    ).write_text(

        best_gnn,

        encoding="utf-8"
    )

    # ----------------------------------------------
    # 4.6 输出开发集结果
    # ----------------------------------------------

    print("=" * 110)
    print("较早验证集1%误报约束评价")
    print("=" * 110)

    print(

        dev_report[[
            "model",
            "ap",
            "recall",
            "fpr",
            "amount_recall"
        ]]
        .sort_values("recall", ascending=False)
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 4.7 输出完整验证集排行榜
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
        .sort_values("fpr1_recall", ascending=False)
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 4.8 输出后半段固定阈值评价
    # ----------------------------------------------

    print("=" * 110)
    print("后半段验证集固定阈值评价")
    print("=" * 110)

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
        .sort_values("recall", ascending=False)
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 4.9 输出重点群体评价
    # ----------------------------------------------

    for group_name in [

        "cold_start",

        "cold_no_E6_past",

        "cold_seen_in_val",

        "long_tail"
    ]:

        subset = group_report[

            group_report["group"] == group_name
        ]

        print("=" * 110)

        print("后半段验证集分组：", group_name)

        print("=" * 110)

        print(

            subset[[
                "model",
                "ap",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "fpr",
                "amount_recall"
            ]]
            .round(6)
            .to_string(index=False)
        )

        subset = local_report[

            local_report["group"] == group_name
        ]

        print("子群体1%误报约束探索性比较：")

        print(

            subset[[
                "model",
                "recall",
                "fpr",
                "amount_recall",
                "tp",
                "fp"
            ]]
            .sort_values("recall", ascending=False)
            .round(6)
            .to_string(index=False)
        )

    return best_gnn


# ==================================================
# 5. 主程序
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--device",

        choices=["cuda", "cpu"],

        default="cuda"
    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=1024
    )

    args = parser.parse_args()

    assert args.batch_size > 0

    if (

        args.device == "cuda"

        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA不可用")

    device = torch.device(args.device)

    torch.set_num_threads(10)

    set_seed(SEED)

    check_attention()

    # ----------------------------------------------
    # 5.1 读取节点特征
    # ----------------------------------------------

    data = load_data(device)

    neighbor_np = np.load(

        BASE_DIR / "gnn_neighbors.npy"
    )

    assert neighbor_np.shape == (

        len(data["labels"]),

        len(data["metadata"]["relations"]),

        data["metadata"]["max_neighbors"]
    )

    assert neighbor_np.min() >= -1

    assert neighbor_np.max() < len(data["labels"])

    data["neighbors"] = torch.from_numpy(

        neighbor_np

    ).to(

        device=device,

        dtype=torch.int32
    )

    del neighbor_np

    # ----------------------------------------------
    # 5.2 读取交易时间
    # ----------------------------------------------

    with np.load(

        BASE_DIR / "gnn_temporal_graph.npz",

        allow_pickle=False

    ) as graph:

        times = graph["transaction_times"]

        ids = np.load(

            BASE_DIR / "gnn_node_transaction_ids.npy"
        )

        assert np.array_equal(

            ids,

            graph["transaction_ids"]
        )

        assert np.array_equal(

            graph["train_mask"],

            np.isin(
                np.arange(len(ids)),
                data["train_rows"]
            )
        )

        assert np.array_equal(

            times[data["val_rows"]],

            data["val_data"]["TransactionDT"].to_numpy()
        )

        assert np.all(times[1:] >= times[:-1])

        assert (
            graph["relation_names"].tolist()
            == data["metadata"]["relations"]
        )

    data["times"] = torch.from_numpy(

        times

    ).to(

        device=device,

        dtype=torch.long
    )

    # ----------------------------------------------
    # 5.3 加载已有预测结果
    # ----------------------------------------------

    previous = pd.read_parquet(

        BASE_DIR / "het_val_scores.parquet"
    )

    assert previous.index.is_unique

    assert len(previous) == len(
        data["val_data"]
    )

    assert previous.index.difference(

        data["val_data"].index

    ).empty

    previous = previous.loc[

        data["val_data"].index
    ]

    metadata_columns = [

        "isFraud",

        "TransactionAmt",

        "TransactionDT",

        "E6_train_support",

        "E6_valid",

        "fusion_split"
    ]

    for col in metadata_columns:

        assert np.array_equal(

            previous[col].to_numpy(),

            data["val_data"][col].to_numpy()
        )

    score_dict = {

        name: previous[name].to_numpy(
            dtype="float64"
        )

        for name in [

            "LGB",

            "CAT_D",

            "SOFT_BEST",

            "MLP_A",

            "MLP_B",

            "SAGE_SELF",

            "SAGE_E1",

            "SAGE_ALL",

            "HET_MEAN",

            "HET_ATTN"
        ]
    }

    # ----------------------------------------------
    # 5.4 依次训练六组优化实验
    # ----------------------------------------------

    training_results = []

    neighbor_results = []

    for name, experiment in EXPERIMENTS.items():

        scores, result, neighbor_report = (
            train_experiment(

                name,

                experiment,

                data,

                args.batch_size
            )
        )

        score_dict[name] = scores

        training_results.append(result)

        neighbor_results.extend(neighbor_report)

        pd.DataFrame(training_results).to_csv(

            BASE_DIR / "gnn_tuning_training.csv",

            index=False
        )

        pd.DataFrame(neighbor_results).to_csv(

            BASE_DIR / "gnn_tuning_neighbors.csv",

            index=False
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

    # ----------------------------------------------
    # 5.5 输出训练汇总
    # ----------------------------------------------

    print("=" * 110)

    print("GNN超参数优化训练汇总")

    print("=" * 110)

    print(

        pd.DataFrame(training_results)

        .round(6)

        .to_string(index=False)
    )

    # ----------------------------------------------
    # 5.6 统一模型评价
    # ----------------------------------------------

    best_gnn = evaluate_models(

        data,

        score_dict
    )

    # ----------------------------------------------
    # 5.7 保存全部模型预测矩阵
    # ----------------------------------------------

    prediction_data = data["val_data"][

        metadata_columns

    ].copy()

    for name, scores in score_dict.items():

        prediction_data[name] = scores

    prediction_data.to_parquet(

        BASE_DIR / "gnn_tuning_val_scores.parquet"
    )

    print("=" * 70)

    print("GNN超参数优化实验全部完成")

    print("新增训练模型数量：", len(EXPERIMENTS))

    print("全部评价模型数量：", len(score_dict))

    print("开发集选出的最优GNN：", best_gnn)

    print("所有新模型预测一致性检查通过")

    print("时间窗口仅保留合法历史邻居")

    print("邻居标签未参与消息聚合")

    print("较晚验证集未参与梯度训练或提前停止")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print("全部实验结果已保存")

    print("=" * 70)


if __name__ == "__main__":

    main()