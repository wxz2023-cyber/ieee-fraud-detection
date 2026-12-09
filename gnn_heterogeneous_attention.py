import argparse
import math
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
    TransactionEncoder,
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


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
MAX_EPOCHS = 30
PATIENCE = 5

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

ATTENTION_DIM = 32


# ==================================================
# 1. 定义带Mask的Softmax
# ==================================================

def masked_softmax(scores, mask):

    # 无效关系不能参与注意力计算
    masked_scores = scores.masked_fill(
        ~mask,
        -1e4
    )

    weights = torch.softmax(
        masked_scores,
        dim=-1
    )

    # 如果全部关系无效，最终返回全0
    weights = weights * mask.to(weights.dtype)

    weights = weights / weights.sum(
        dim=-1,
        keepdim=True
    ).clamp_min(1e-12)

    return weights


# ==================================================
# 2. 定义异构时序图注意力网络
# ==================================================

class FraudHeterogeneousGNN(nn.Module):

    def __init__(
        self,
        numeric_dim,
        cardinalities,
        num_relations,
        mode="attention",
        embedding_dim=8,
        hidden_dim=128,
        dropout=0.15,
        attention_dim=32
    ):

        super().__init__()

        assert mode in ["mean", "attention"]

        self.mode = mode

        self.num_relations = num_relations

        self.hidden_dim = hidden_dim

        self.attention_dim = attention_dim

        # ------------------------------------------
        # 2.1 共享交易特征编码器
        # ------------------------------------------

        self.encoder = TransactionEncoder(
            numeric_dim=numeric_dim,
            cardinalities=cardinalities,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        # ------------------------------------------
        # 2.2 每种关系独立的特征变换矩阵
        # ------------------------------------------

        self.relation_transforms = nn.ModuleList([

            nn.Linear(
                hidden_dim,
                hidden_dim,
                bias=False
            )

            for _ in range(num_relations)
        ])

        self.activation = nn.GELU()

        # ------------------------------------------
        # 2.3 Query和Key变换
        # ------------------------------------------

        self.query = nn.Linear(
            hidden_dim,
            attention_dim,
            bias=False
        )

        self.key = nn.Linear(
            hidden_dim,
            attention_dim,
            bias=False
        )

        # 每种关系拥有独立注意力偏置
        self.relation_bias = nn.Parameter(
            torch.zeros(num_relations)
        )

        # ------------------------------------------
        # 2.4 图更新网络
        # ------------------------------------------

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
        neighbors,
        return_attention=False
    ):

        batch_size = len(rows)

        # ------------------------------------------
        # 2.5 读取八种关系的历史邻居
        # ------------------------------------------

        neighbor_ids = neighbors[rows].long()

        # [B, 8, 20]
        assert neighbor_ids.shape[1] == (
            self.num_relations
        )

        neighbor_mask = neighbor_ids >= 0

        # 判断每种关系是否存在历史邻居
        # [B, 8]
        relation_mask = neighbor_mask.any(
            dim=2
        )

        # 避免-1被解释为最后一个节点
        safe_ids = torch.where(

            neighbor_mask,

            neighbor_ids,

            rows[:, None, None]
        )

        # ------------------------------------------
        # 2.6 批次内节点去重
        # ------------------------------------------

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

        # ------------------------------------------
        # 2.7 共享交易特征编码
        # ------------------------------------------

        encoded = self.encoder(

            x_num[unique_ids],

            x_cat[unique_ids]
        )

        # 当前交易自身表示
        # [B, 128]
        self_h = encoded[
            inverse[:batch_size]
        ]

        # 历史邻居表示
        # [B, 8, 20, 128]
        history_h = encoded[
            inverse[batch_size:]
        ].reshape(

            batch_size,

            self.num_relations,

            neighbor_ids.shape[2],

            self.hidden_dim
        )

        # ------------------------------------------
        # 2.8 各种关系分别进行平均聚合
        # ------------------------------------------

        history_h = history_h.masked_fill(

            ~neighbor_mask.unsqueeze(-1),

            0.0
        )

        # [B, 8, 128]
        relation_sum = history_h.sum(
            dim=2
        )

        # [B, 8, 1]
        relation_count = neighbor_mask.sum(

            dim=2,

            keepdim=True
        )

        relation_mean = (

            relation_sum

            / relation_count.clamp_min(1)
        )

        # ------------------------------------------
        # 2.9 独立关系特征变换
        # ------------------------------------------

        transformed = []

        for r, layer in enumerate(
            self.relation_transforms
        ):

            relation_h = layer(
                relation_mean[:, r, :]
            )

            relation_h = self.activation(
                relation_h
            )

            transformed.append(relation_h)

        # [B, 8, 128]
        relation_h = torch.stack(

            transformed,

            dim=1
        )

        relation_h = relation_h.masked_fill(

            ~relation_mask.unsqueeze(-1),

            0.0
        )

        # ------------------------------------------
        # 2.10 计算不同关系的融合权重
        # ------------------------------------------

        if self.mode == "mean":

            # HET_MEAN：所有有效关系等权
            weights = relation_mask.float()

            weights = weights / weights.sum(

                dim=1,

                keepdim=True

            ).clamp_min(1)

        else:

            # HET_ATTN：自适应注意力

            # [B, 32]
            q = self.query(self_h)

            # [B, 8, 32]
            k = self.key(relation_h)

            # [B, 8]
            attention_scores = (

                q.unsqueeze(1) * k

            ).sum(dim=-1)

            attention_scores = (

                attention_scores

                / math.sqrt(self.attention_dim)

                + self.relation_bias
            )

            weights = masked_softmax(

                attention_scores,

                relation_mask
            )

        # ------------------------------------------
        # 2.11 加权融合八种关系表示
        # ------------------------------------------

        # [B, 8, 128] -> [B, 128]
        graph_h = (

            relation_h

            * weights.unsqueeze(-1)

        ).sum(dim=1)

        # ------------------------------------------
        # 2.12 融合自身表示与图表示
        # ------------------------------------------

        combined = torch.cat(

            [
                self_h,
                graph_h
            ],

            dim=1
        )

        h = self.graph_update(
            combined
        )

        logits = self.classifier(
            h
        ).squeeze(-1)

        if return_attention:

            return (
                logits,
                weights,
                relation_mask
            )

        return logits


# ==================================================
# 3. 验证注意力掩码机制
# ==================================================

def check_attention():

    scores = torch.tensor([

        [2.0, 1.0, 0.0],

        [1.0, 2.0, 3.0],

        [1.0, 2.0, 3.0]
    ])

    mask = torch.tensor([

        [True, True, True],

        [True, False, True],

        [False, False, False]
    ])

    weights = masked_softmax(
        scores,
        mask
    )

    assert torch.allclose(

        weights[0].sum(),

        torch.tensor(1.0)
    )

    assert torch.allclose(

        weights[1].sum(),

        torch.tensor(1.0)
    )

    assert weights[1, 1].item() == 0

    assert weights[2].sum().item() == 0

    assert torch.isfinite(weights).all()

    print("注意力Mask检查：通过")

    print("注意力权重测试：")

    print(weights)


# ==================================================
# 4. 训练单个异构图模型
# ==================================================

def train_experiment(
    name,
    mode,
    data,
    batch_size
):

    set_seed(SEED)

    device = data["x_num"].device

    config = dict(
        data["model_config"]
    )

    config.update({

        "num_relations": len(
            data["metadata"]["relations"]
        ),

        "mode": mode,

        "attention_dim": ATTENTION_DIM
    })

    model = FraudHeterogeneousGNN(
        **config
    ).to(device)

    # 等权模型不需要训练注意力层
    if mode == "mean":

        for parameter in model.query.parameters():
            parameter.requires_grad_(False)

        for parameter in model.key.parameters():
            parameter.requires_grad_(False)

        model.relation_bias.requires_grad_(False)

    optimizer = torch.optim.AdamW(

        [
            p for p in model.parameters()
            if p.requires_grad
        ],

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

    y_dev = data["labels"][dev_rows]

    best_ap = -np.inf

    best_epoch = 0

    best_state = None

    bad_epochs = 0

    history = []

    total_parameters = sum(

        p.numel()

        for p in model.parameters()
    )

    trainable_parameters = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    print("=" * 70)

    print("当前训练模型：", name)

    print("融合方式：", mode)

    print("总参数数量：", total_parameters)

    print("可训练参数数量：", trainable_parameters)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    start = time.time()

    # ----------------------------------------------
    # 4.1 逐轮训练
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

    assert best_state is not None

    peak_memory = (

        torch.cuda.max_memory_allocated(device)
        / 1024 ** 3

        if device.type == "cuda"

        else 0.0
    )

    # ----------------------------------------------
    # 4.2 保存最佳模型
    # ----------------------------------------------

    model.load_state_dict(best_state)

    model_path = (
        BASE_DIR / f"{name}_model.pt"
    )

    torch.save({

        "model_state": best_state,

        "model_config": config,

        "best_epoch": best_epoch,

        "best_dev_ap": float(best_ap)

    }, model_path)

    # ----------------------------------------------
    # 4.3 重新加载检查预测一致性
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

        data,

        dev_rows,

        batch_size
    )

    restored_scores = predict(

        restored_model,

        data,

        dev_rows,

        batch_size
    )

    score_gap = np.max(

        np.abs(old_scores - restored_scores)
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
    # 4.4 预测后半段验证集
    # ----------------------------------------------

    scores = np.empty(
        len(val_rows),
        dtype="float64"
    )

    scores[fit_mask] = restored_scores

    scores[check_mask] = predict(

        restored_model,

        data,

        val_rows[check_mask],

        batch_size
    )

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

    result = {

        "model": name,

        "mode": mode,

        "best_epoch": best_epoch,

        "best_dev_ap": best_ap,

        "total_parameters": total_parameters,

        "trainable_parameters": trainable_parameters,

        "train_seconds": train_seconds,

        "peak_memory_gb": peak_memory,

        "max_score_gap": score_gap
    }

    print("最佳Epoch：", best_epoch)

    print("最佳开发集AP：", best_ap)

    print("预测一致性检查：通过")

    return scores, result


# ==================================================
# 5. 提取模型学习到的关系注意力权重
# ==================================================

@torch.no_grad()
def analyze_attention(
    data,
    batch_size
):

    device = data["x_num"].device

    checkpoint = torch.load(

        BASE_DIR / "HET_ATTN_model.pt",

        map_location="cpu",

        weights_only=True
    )

    model = FraudHeterogeneousGNN(

        **checkpoint["model_config"]

    ).to(device)

    model.load_state_dict(

        checkpoint["model_state"]
    )

    model.eval()

    # 只分析后半段验证集
    check_mask = data["check_mask"]

    rows = data["val_rows"][check_mask]

    rows = torch.as_tensor(

        rows,

        dtype=torch.long,

        device=device
    )

    weight_list = []

    mask_list = []

    for batch_rows in rows.split(
        batch_size
    ):

        _, weights, relation_mask = model(

            data["x_num"],

            data["x_cat"],

            batch_rows,

            data["neighbors"],

            return_attention=True
        )

        assert torch.isfinite(weights).all()

        assert torch.all(

            weights[~relation_mask] == 0
        )

        expected_sum = relation_mask.any(

            dim=1

        ).to(weights.dtype)

        assert torch.allclose(

            weights.sum(dim=1),

            expected_sum,

            atol=1e-6
        )

        weight_list.append(
            weights.cpu().numpy()
        )

        mask_list.append(
            relation_mask.cpu().numpy()
        )

    weights = np.concatenate(weight_list)

    available = np.concatenate(mask_list)

    relations = data["metadata"]["relations"]

    groups = build_groups(data)

    groups["all"] = np.ones(

        len(data["val_rows"]),

        dtype=bool
    )

    results = []

    # ----------------------------------------------
    # 5.1 各群体、各关系注意力统计
    # ----------------------------------------------

    for group_name, full_mask in groups.items():

        group_mask = full_mask[check_mask]

        if not group_mask.any():

            continue

        for j, relation in enumerate(relations):

            valid_mask = (

                group_mask

                & available[:, j]
            )

            results.append({

                "group": group_name,

                "relation": relation,

                "transaction_count": int(
                    group_mask.sum()
                ),

                "available_rate": (

                    available[group_mask, j].mean()
                ),

                "mean_attention": (

                    weights[group_mask, j].mean()
                ),

                "attention_when_available": (

                    weights[valid_mask, j].mean()

                    if valid_mask.any()

                    else np.nan
                )
            })

    report = pd.DataFrame(results)

    report.to_csv(

        BASE_DIR / "het_attention_report.csv",

        index=False
    )

    # ----------------------------------------------
    # 5.2 保存逐笔交易注意力权重
    # ----------------------------------------------

    val_ids = data["val_data"].index.to_numpy()

    attention_data = pd.DataFrame({

        "TransactionID": val_ids[check_mask]
    })

    for j, relation in enumerate(relations):

        attention_data[
            f"attention_{relation}"
        ] = weights[:, j]

        attention_data[
            f"available_{relation}"
        ] = available[:, j]

    attention_data.to_parquet(

        BASE_DIR / "het_attention_weights.parquet",

        index=False
    )

    # ----------------------------------------------
    # 5.3 输出主要群体结果
    # ----------------------------------------------

    for group_name in [

        "all",

        "cold_start",

        "cold_no_E6_past",

        "cold_seen_in_val",

        "long_tail"
    ]:

        subset = report[

            report["group"] == group_name
        ]

        print("=" * 80)

        print("关系注意力分析：", group_name)

        print("=" * 80)

        print(

            subset[[

                "relation",

                "available_rate",

                "mean_attention",

                "attention_when_available"
            ]]

            .sort_values(

                "mean_attention",

                ascending=False
            )

            .round(6)

            .to_string(index=False)
        )


# ==================================================
# 6. 统一评价所有模型
# ==================================================

def evaluate_models(
    data,
    score_dict
):

    y = data["labels"][data["val_rows"]]

    amount = data["amount"]

    fit_mask = data["fit_mask"]

    check_mask = data["check_mask"]

    groups = build_groups(data)

    dev_results = []

    full_results = []

    check_results = []

    group_results = []

    local_results = []

    for name, scores in score_dict.items():

        assert len(scores) == len(y)

        assert np.isfinite(scores).all()

        assert ((scores >= 0) & (scores <= 1)).all()

        # ------------------------------------------
        # 6.1 较早验证集确定业务阈值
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

        dev_results.append(result)

        # ------------------------------------------
        # 6.2 完整验证集探索性评价
        # ------------------------------------------

        full_thresholds = find_thresholds(
            y, scores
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
        # 6.3 后半段固定阈值评价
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

        # ------------------------------------------
        # 6.4 群体评价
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

                "transaction_count": int(mask.sum()),

                "fraud_count": int(y[mask].sum())
            })

            group_results.append(result)

            # --------------------------------------
            # 相同子群体1%误报约束的探索性比较
            # 仅用于诊断，不是部署阈值
            # --------------------------------------

            if len(np.unique(y[mask])) == 2:

                local_threshold = find_thresholds(

                    y[mask],

                    scores[mask]

                )["fpr1"]

                result = evaluate(

                    y[mask],

                    scores[mask],

                    amount[mask],

                    local_threshold
                )

                result.update({

                    "model": name,

                    "group": group_name
                })

                local_results.append(result)

    # ----------------------------------------------
    # 6.5 根据开发集选择最佳异构模型
    # ----------------------------------------------

    dev_report = pd.DataFrame(dev_results)

    candidates = dev_report[

        dev_report["model"].isin([

            "HET_MEAN",

            "HET_ATTN"
        ])
    ]

    best_model = candidates.sort_values(

        ["recall", "ap", "amount_recall"],

        ascending=False

    ).iloc[0]["model"]

    full_report = pd.DataFrame(full_results)

    check_report = pd.DataFrame(check_results)

    group_report = pd.DataFrame(group_results)

    local_report = pd.DataFrame(local_results)

    full_summary = build_summary(
        full_report
    )

    check_summary = build_summary(
        check_report
    )

    reports = {

        "het_development_report.csv":
            dev_report,

        "het_full_comparison.csv":
            full_report,

        "het_temporal_comparison.csv":
            check_report,

        "het_full_summary.csv":
            full_summary,

        "het_temporal_summary.csv":
            check_summary,

        "het_group_comparison.csv":
            group_report,

        "het_subgroup_fixed_fpr.csv":
            local_report
    }

    for filename, report in reports.items():

        report.to_csv(

            BASE_DIR / filename,

            index=False
        )

    (
        BASE_DIR / "het_selected_model.txt"
    ).write_text(

        best_model,

        encoding="utf-8"
    )

    # ----------------------------------------------
    # 6.6 输出开发集评价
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
    # 6.7 输出完整验证集结果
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
    # 6.8 输出后半段固定阈值评价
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
    # 6.9 输出群体结果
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

        print("=" * 100)

        print("后半段验证集分组：", group_name)

        print("=" * 100)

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

        subset = local_report[

            local_report["group"] == group_name
        ]

        print("相同子群体1%误报约束探索性比较：")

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

    return best_model


# ==================================================
# 7. 主程序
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

    print("训练设备：", device)

    # 注意力掩码验证
    check_attention()

    # ----------------------------------------------
    # 7.1 复用之前的数据管道
    # ----------------------------------------------

    data = load_data(device)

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

    assert neighbor_np.max() < len(data["labels"])

    data["neighbors"] = torch.from_numpy(

        neighbor_np

    ).to(

        device=device,

        dtype=torch.int32
    )

    del neighbor_np

    print("关系类型：", relations)

    print("邻居张量：", data["neighbors"].shape)

    # ----------------------------------------------
    # 7.2 读取之前所有模型的预测
    # ----------------------------------------------

    previous = pd.read_parquet(

        BASE_DIR / "sage_val_scores.parquet"
    )

    assert previous.index.is_unique

    assert len(previous) == len(data["val_data"])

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

            "MLP_B",

            "SAGE_SELF",

            "SAGE_E1",

            "SAGE_ALL"
        ]
    }

    # ----------------------------------------------
    # 7.3 定义两组新实验
    # ----------------------------------------------

    experiments = {

        "HET_MEAN": "mean",

        "HET_ATTN": "attention"
    }

    training_results = []

    for name, mode in experiments.items():

        scores, result = train_experiment(

            name,

            mode,

            data,

            args.batch_size
        )

        score_dict[name] = scores

        training_results.append(result)

        pd.DataFrame(training_results).to_csv(

            BASE_DIR / "het_training_summary.csv",

            index=False
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

    print("=" * 110)

    print("异构图神经网络训练汇总")

    print("=" * 110)

    print(

        pd.DataFrame(training_results)

        .round(6)

        .to_string(index=False)
    )

    # ----------------------------------------------
    # 7.4 统一模型评价
    # ----------------------------------------------

    best_model = evaluate_models(

        data,

        score_dict
    )

    # ----------------------------------------------
    # 7.5 分析关系注意力
    # ----------------------------------------------

    analyze_attention(

        data,

        args.batch_size
    )

    # ----------------------------------------------
    # 7.6 保存逐笔预测结果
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

        BASE_DIR / "het_val_scores.parquet"
    )

    print("=" * 60)

    print("异构时序图注意力网络实验全部完成")

    print("新增训练模型数量：", len(experiments))

    print("开发集选出的最佳异构GNN：", best_model)

    print("每种关系独立进行特征变换")

    print("无效关系注意力权重为0")

    print("历史邻居采用严格时序索引")

    print("邻居欺诈标签未参与消息聚合")

    print("模型重新加载预测检查通过")

    print("较晚验证集未参与梯度训练或提前停止")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print("全部实验结果已保存")

    print("=" * 60)


if __name__ == "__main__":

    main()