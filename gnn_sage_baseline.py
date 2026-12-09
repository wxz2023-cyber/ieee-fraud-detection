import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.metrics import average_precision_score, roc_auc_score

from gnn_mlp_baseline import (
    TransactionEncoder,
    load_data,
    set_seed,
    evaluate,
    find_thresholds,
    build_groups,
    build_summary
)


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
MAX_EPOCHS = 30
PATIENCE = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001


# ==================================================
# 1. 跨关系邻居去重
# ==================================================

def unique_neighbor_mask(neighbor_ids):

    # 每一行代表当前交易的全部历史邻居
    # 排序后，相同交易ID会排列在一起
    sorted_ids = torch.sort(
        neighbor_ids,
        dim=1
    ).values

    first = torch.ones(
        (sorted_ids.shape[0], 1),
        dtype=torch.bool,
        device=sorted_ids.device
    )

    different = torch.cat(
        [
            first,
            sorted_ids[:, 1:] != sorted_ids[:, :-1]
        ],
        dim=1
    )

    # 排除-1填充位置及重复邻居
    mask = (sorted_ids >= 0) & different

    return sorted_ids, mask


# ==================================================
# 2. 定义邻居平均聚合函数
# ==================================================

def masked_mean(neighbor_h, mask):

    # neighbor_h: [B, K, H]
    # mask: [B, K]

    neighbor_h = neighbor_h.masked_fill(
        ~mask.unsqueeze(-1),
        0.0
    )

    total = neighbor_h.sum(dim=1)

    counts = mask.sum(
        dim=1,
        keepdim=True
    )

    # 没有邻居时，分母设为1，避免除以0
    mean = total / counts.clamp(min=1)

    return mean


# ==================================================
# 3. 定义GraphSAGE模型
# ==================================================

class FraudGraphSAGE(nn.Module):

    def __init__(
        self,
        numeric_dim,
        cardinalities,
        relation_indices,
        embedding_dim=8,
        hidden_dim=128,
        dropout=0.15
    ):

        super().__init__()

        self.relation_indices = list(
            relation_indices
        )

        # 复用之前MLP中的交易编码器
        self.encoder = TransactionEncoder(
            numeric_dim=numeric_dim,
            cardinalities=cardinalities,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        # 当前交易128维 + 邻居128维
        self.graph_update = nn.Sequential(

            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            ),

            nn.LayerNorm(hidden_dim),

            nn.GELU(),

            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(
            hidden_dim,
            1
        )

    def forward(
        self,
        x_num,
        x_cat,
        rows,
        neighbors
    ):

        batch_size = len(rows)

        # ------------------------------------------
        # 3.1 SAGE_SELF对照模型
        # ------------------------------------------

        if not self.relation_indices:

            self_h = self.encoder(
                x_num[rows],
                x_cat[rows]
            )

            # 不读取任何历史邻居
            neighbor_h = torch.zeros_like(self_h)

        else:

            # --------------------------------------
            # 3.2 获取当前批次历史邻居
            # --------------------------------------

            neighbor_ids = neighbors[rows]

            neighbor_ids = neighbor_ids[
                :,
                self.relation_indices,
                :
            ]

            # [B, R, K] -> [B, R*K]
            neighbor_ids = neighbor_ids.reshape(
                batch_size,
                -1
            ).long()

            # --------------------------------------
            # 3.3 去除跨关系重复邻居
            # --------------------------------------

            neighbor_ids, mask = unique_neighbor_mask(
                neighbor_ids
            )

            # 无效位置临时替换为当前交易ID
            # 后续通过mask将其贡献清零
            safe_ids = torch.where(
                mask,
                neighbor_ids,
                rows[:, None]
            )

            # --------------------------------------
            # 3.4 批次内唯一交易节点
            # --------------------------------------

            all_ids = torch.cat(
                [
                    rows,
                    safe_ids.reshape(-1)
                ],
                dim=0
            )

            unique_ids, inverse = torch.unique(
                all_ids,
                return_inverse=True
            )

            # --------------------------------------
            # 3.5 共享交易特征编码
            # --------------------------------------

            encoded = self.encoder(
                x_num[unique_ids],
                x_cat[unique_ids]
            )

            # 恢复当前交易的Embedding
            self_h = encoded[
                inverse[:batch_size]
            ]

            # 恢复历史邻居的Embedding
            history_h = encoded[
                inverse[batch_size:]
            ]

            history_h = history_h.reshape(
                batch_size,
                neighbor_ids.shape[1],
                -1
            )

            # --------------------------------------
            # 3.6 GraphSAGE平均消息聚合
            # --------------------------------------

            neighbor_h = masked_mean(
                history_h,
                mask
            )

        # ------------------------------------------
        # 3.7 拼接自身与邻居表示
        # ------------------------------------------

        combined = torch.cat(
            [
                self_h,
                neighbor_h
            ],
            dim=1
        )

        # [B, 256] -> [B, 128]
        h = self.graph_update(combined)

        # [B, 128] -> [B]
        logits = self.classifier(h).squeeze(-1)

        return logits


# ==================================================
# 4. 小样本验证邻居去重与平均聚合
# ==================================================

def check_aggregation():

    ids = torch.tensor([
        [5, 2, 5, -1, 7, 2],
        [-1, -1, -1, -1, -1, -1]
    ])

    sorted_ids, mask = unique_neighbor_mask(ids)

    assert sorted_ids[0][mask[0]].tolist() == [
        2, 5, 7
    ]

    assert mask[1].sum().item() == 0

    h = torch.tensor([
        [
            [0.6, 0.4],
            [0.8, 0.2],
            [0.4, 0.6],
            [100.0, 100.0]
        ],
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
            [4.0, 4.0]
        ]
    ])

    valid = torch.tensor([
        [True, True, True, False],
        [False, False, False, False]
    ])

    result = masked_mean(h, valid)

    expected = torch.tensor([
        [0.6, 0.4],
        [0.0, 0.0]
    ])

    assert torch.allclose(
        result,
        expected,
        atol=1e-6
    )

    print("邻居去重检查：通过")
    print("平均聚合检查：通过")
    print("无邻居情况检查：通过")
    print("聚合测试结果：")
    print(result)


# ==================================================
# 5. 定义批量预测函数
# ==================================================

@torch.no_grad()
def predict(model, data, rows, batch_size):

    model.eval()

    rows = torch.as_tensor(
        rows,
        dtype=torch.long,
        device=data["x_num"].device
    )

    predictions = []

    for batch_rows in rows.split(batch_size):

        logits = model(
            data["x_num"],
            data["x_cat"],
            batch_rows,
            data["neighbors"]
        )

        scores = torch.sigmoid(logits)

        predictions.append(
            scores.cpu().numpy()
        )

    scores = np.concatenate(
        predictions
    ).astype("float64")

    assert np.isfinite(scores).all()

    assert (
        (scores >= 0) & (scores <= 1)
    ).all()

    return scores


# ==================================================
# 6. 训练一个Epoch
# ==================================================

def train_one_epoch(
    model,
    optimizer,
    criterion,
    data,
    train_rows,
    batch_size
):

    model.train()

    device = data["x_num"].device

    order = torch.randperm(
        len(train_rows),
        device=device
    )

    shuffled_rows = train_rows[order]

    total_loss = torch.zeros(
        (),
        device=device
    )

    for batch_rows in shuffled_rows.split(
        batch_size
    ):

        batch_y = data["y_tensor"][
            batch_rows
        ]

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            data["x_num"],
            data["x_cat"],
            batch_rows,
            data["neighbors"]
        )

        loss = criterion(
            logits,
            batch_y
        )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += (
            loss.detach()
            * len(batch_rows)
        )

    mean_loss = (
        total_loss.item()
        / len(train_rows)
    )

    assert np.isfinite(mean_loss)

    return mean_loss


# ==================================================
# 7. 训练完整GraphSAGE模型
# ==================================================

def train_experiment(
    name,
    relation_indices,
    data,
    batch_size
):

    set_seed(SEED)

    device = data["x_num"].device

    config = dict(
        data["model_config"]
    )

    config["relation_indices"] = (
        relation_indices
    )

    model = FraudGraphSAGE(
        **config
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.BCEWithLogitsLoss()

    train_rows = torch.as_tensor(
        data["train_rows"],
        dtype=torch.long,
        device=device
    )

    val_rows = data["val_rows"]

    fit_mask = data["fit_mask"]
    check_mask = data["check_mask"]

    dev_rows = val_rows[fit_mask]
    check_rows = val_rows[check_mask]

    y_dev = data["labels"][dev_rows]

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 70)
    print("当前模型：", name)
    print("关系索引：", relation_indices)
    print("模型参数量：", parameter_count)
    print("Batch Size：", batch_size)
    print("=" * 70)

    best_ap = -np.inf

    best_epoch = 0

    best_state = None

    bad_epochs = 0

    history = []

    start = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ----------------------------------------------
    # 7.1 逐轮训练
    # ----------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        train_loss = train_one_epoch(
            model,
            optimizer,
            criterion,
            data,
            train_rows,
            batch_size
        )

        dev_scores = predict(
            model,
            data,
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
            "train_loss": train_loss,
            "dev_ap": dev_ap,
            "dev_roc_auc": dev_auc,
            "seconds": seconds
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {train_loss:.6f} | "
            f"AP {dev_ap:.6f} | "
            f"ROC-AUC {dev_auc:.6f} | "
            f"{seconds:.2f}s"
            + (" | Best" if improved else "")
        )

        if bad_epochs >= PATIENCE:

            print("触发提前停止")

            break

    train_seconds = time.time() - start

    assert best_state is not None

    peak_memory_gb = 0.0

    if device.type == "cuda":

        peak_memory_gb = (
            torch.cuda.max_memory_allocated(device)
            / 1024 ** 3
        )

    # ----------------------------------------------
    # 7.2 保存最佳模型
    # ----------------------------------------------

    model.load_state_dict(best_state)

    model_path = (
        BASE_DIR / f"{name}_model.pt"
    )

    torch.save(
        {
            "model_state": best_state,
            "model_config": config,
            "best_epoch": best_epoch,
            "best_dev_ap": float(best_ap)
        },
        model_path
    )

    # ----------------------------------------------
    # 7.3 重新加载并检查预测一致性
    # ----------------------------------------------

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    loaded_model = FraudGraphSAGE(
        **checkpoint["model_config"]
    ).to(device)

    loaded_model.load_state_dict(
        checkpoint["model_state"]
    )

    old_scores = predict(
        model,
        data,
        dev_rows,
        batch_size
    )

    dev_scores = predict(
        loaded_model,
        data,
        dev_rows,
        batch_size
    )

    score_gap = np.max(
        np.abs(old_scores - dev_scores)
    )

    restored_ap = average_precision_score(
        y_dev,
        dev_scores
    )

    assert score_gap < 1e-6

    assert abs(
        restored_ap - best_ap
    ) < 1e-5

    print("预测一致性检查：通过")

    # ----------------------------------------------
    # 7.4 预测后半段验证集
    # ----------------------------------------------

    check_scores = predict(
        loaded_model,
        data,
        check_rows,
        batch_size
    )

    scores = np.empty(
        len(val_rows),
        dtype="float64"
    )

    scores[fit_mask] = dev_scores

    scores[check_mask] = check_scores

    # ----------------------------------------------
    # 7.5 保存实验结果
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

    print("=" * 60)
    print("最佳Epoch：", best_epoch)
    print("最佳开发集AP：", best_ap)
    print("重新加载后AP：", restored_ap)
    print("最大预测误差：", score_gap)
    print("训练耗时：", round(train_seconds, 2))
    print("GPU峰值分配显存GiB：", peak_memory_gb)

    result = {
        "model": name,
        "best_epoch": best_epoch,
        "best_dev_ap": best_ap,
        "parameter_count": parameter_count,
        "train_seconds": train_seconds,
        "peak_memory_gb": peak_memory_gb,
        "max_score_gap": score_gap,
        "relation_count": len(relation_indices),
        "batch_size": batch_size
    }

    return scores, result


# ==================================================
# 8. 统一评价函数
# ==================================================

def evaluate_all_models(data, score_dict):

    y = data["labels"][
        data["val_rows"]
    ]

    amount = data["amount"]

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    groups = build_groups(data)

    development_results = []
    full_results = []
    check_results = []
    group_results = []
    threshold_results = []

    for name, scores in score_dict.items():

        assert len(scores) == len(y)
        assert np.isfinite(scores).all()

        # ------------------------------------------
        # 8.1 较早验证集确定阈值
        # ------------------------------------------

        dev_thresholds = find_thresholds(
            y[fit_mask],
            scores[fit_mask]
        )

        result = evaluate(
            y[fit_mask],
            scores[fit_mask],
            amount[fit_mask],
            dev_thresholds["fpr1"]
        )

        result["model"] = name

        development_results.append(result)

        # ------------------------------------------
        # 8.2 后半段固定阈值评价
        # ------------------------------------------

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

            threshold_results.append({
                "model": name,
                "strategy": strategy,
                "threshold": threshold
            })

        # ------------------------------------------
        # 8.3 完整验证集探索性评价
        # ------------------------------------------

        full_thresholds = find_thresholds(
            y,
            scores
        )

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

        # ------------------------------------------
        # 8.4 后半段冷启动与长尾评价
        # ------------------------------------------

        threshold = dev_thresholds["fpr1"]

        for group_name, group_mask in groups.items():

            mask = check_mask & group_mask

            if not mask.any():
                continue

            result = evaluate(
                y[mask],
                scores[mask],
                amount[mask],
                threshold
            )

            result.update({
                "model": name,
                "group": group_name,
                "transaction_count": int(mask.sum()),
                "fraud_count": int(y[mask].sum())
            })

            group_results.append(result)

    # ----------------------------------------------
    # 8.5 根据开发集选择最佳有图模型
    # ----------------------------------------------

    development_report = pd.DataFrame(
        development_results
    )

    candidates = development_report[
        development_report["model"].isin(
            ["SAGE_E1", "SAGE_ALL"]
        )
    ]

    best_sage = candidates.sort_values(
        ["recall", "ap", "amount_recall"],
        ascending=False
    ).iloc[0]["model"]

    # ----------------------------------------------
    # 8.6 保存全部报告
    # ----------------------------------------------

    full_report = pd.DataFrame(full_results)

    check_report = pd.DataFrame(check_results)

    group_report = pd.DataFrame(group_results)

    full_summary = build_summary(full_report)

    check_summary = build_summary(check_report)

    reports = {
        "sage_development_report.csv":
            development_report,

        "sage_full_comparison.csv":
            full_report,

        "sage_temporal_comparison.csv":
            check_report,

        "sage_full_summary.csv":
            full_summary,

        "sage_temporal_summary.csv":
            check_summary,

        "sage_group_comparison.csv":
            group_report,

        "sage_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(
            BASE_DIR / filename,
            index=False
        )

    (
        BASE_DIR / "sage_selected_model.txt"
    ).write_text(
        best_sage,
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 8.7 输出开发集评价
    # ----------------------------------------------

    print("=" * 110)
    print("较早验证集1%误报约束评价")
    print("=" * 110)

    print(
        development_report[[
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
    # 8.8 输出完整验证集排行榜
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
    # 8.9 输出后半段固定阈值评价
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
    # 8.10 输出关键群体评价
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
                "precision",
                "recall",
                "f1",
                "fpr",
                "ap",
                "roc_auc",
                "amount_recall"
            ]]
            .round(6)
            .to_string(index=False)
        )

    return best_sage


# ==================================================
# 9. 主程序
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

    print("PyTorch版本：", torch.__version__)
    print("训练设备：", device)

    if device.type == "cuda":

        print(
            "GPU名称：",
            torch.cuda.get_device_name(0)
        )

    # ----------------------------------------------
    # 9.1 检查聚合函数
    # ----------------------------------------------

    check_aggregation()

    # ----------------------------------------------
    # 9.2 加载原始节点特征
    # ----------------------------------------------

    data = load_data(device)

    # ----------------------------------------------
    # 9.3 加载历史邻居张量
    # ----------------------------------------------

    neighbor_np = np.load(
        BASE_DIR / "gnn_neighbors.npy"
    )

    relations = data["metadata"]["relations"]

    max_neighbors = data["metadata"]["max_neighbors"]

    assert neighbor_np.shape == (
        len(data["labels"]),
        len(relations),
        max_neighbors
    )

    assert neighbor_np.min() >= -1

    assert neighbor_np.max() < len(
        data["labels"]
    )

    data["neighbors"] = torch.from_numpy(
        neighbor_np
    ).to(
        device=device,
        dtype=torch.int32
    )

    del neighbor_np

    print(
        "邻居张量维度：",
        tuple(data["neighbors"].shape)
    )

    print("图关系类型：", relations)

    # ----------------------------------------------
    # 9.4 加载已有MLP及传统模型预测
    # ----------------------------------------------

    previous = pd.read_parquet(
        BASE_DIR / "mlp_val_scores.parquet"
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

    for col in [
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "fusion_split"
    ]:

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
            "MLP_B"
        ]
    }

    # ----------------------------------------------
    # 9.5 定义三组控制变量实验
    # ----------------------------------------------

    experiments = {

        "SAGE_SELF": [],

        "SAGE_E1": [
            relations.index("E1")
        ],

        "SAGE_ALL": list(
            range(len(relations))
        )
    }

    training_results = []

    # ----------------------------------------------
    # 9.6 依次训练模型
    # ----------------------------------------------

    for name, relation_indices in experiments.items():

        scores, result = train_experiment(
            name,
            relation_indices,
            data,
            args.batch_size
        )

        score_dict[name] = scores

        training_results.append(result)

        pd.DataFrame(training_results).to_csv(
            BASE_DIR / "sage_training_summary.csv",
            index=False
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

    # ----------------------------------------------
    # 9.7 输出训练汇总
    # ----------------------------------------------

    print("=" * 110)
    print("GraphSAGE训练汇总")
    print("=" * 110)

    print(
        pd.DataFrame(training_results)
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 9.8 统一模型评价
    # ----------------------------------------------

    best_sage = evaluate_all_models(
        data,
        score_dict
    )

    # ----------------------------------------------
    # 9.9 保存逐笔交易预测结果
    # ----------------------------------------------

    prediction_data = data["val_data"][[
        "isFraud",
        "TransactionAmt",
        "TransactionDT",
        "E6_train_support",
        "E6_valid",
        "fusion_split"
    ]].copy()

    for name, scores in score_dict.items():

        prediction_data[name] = scores

    prediction_data.to_parquet(
        BASE_DIR / "sage_val_scores.parquet"
    )

    print("=" * 60)
    print("GraphSAGE实验全部完成")
    print("训练模型数量：", len(experiments))
    print("开发集选出的最佳GNN：", best_sage)
    print("全部模型预测一致性检查通过")
    print("历史邻居采用严格时序索引")
    print("邻居欺诈标签未参与消息聚合")
    print("跨关系重复邻居已去除")
    print("较晚验证集未参与梯度训练或提前停止")
    print("测试集未参与实验")
    print("原始数据未被修改")
    print("全部实验结果已保存")
    print("=" * 60)


if __name__ == "__main__":

    main()