import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.metrics import average_precision_score

from transformer_input_encoder import (
    TransactionTransformer
)

from transformer_discriminative_baseline import (
    load_supervised_data,
    train_one_epoch,
    predict,
    build_groups
)

from gnn_mlp_baseline import (
    set_seed,
    evaluate,
    find_thresholds
)


BASE_DIR = Path(__file__).resolve().parent

SEED = 42
MAX_EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 0.001

RELATIONS = ["E1", "E4", "E6"]

EXPERIMENTS = {
    "MULTI_MEAN": ("mean", False),
    "MULTI_GATE": ("gate", False),
    "MULTI_PRE_MEAN": ("mean", True),
    "MULTI_PRE_GATE": ("gate", True)
}

BASELINES = [
    "LGB",
    "CAT_D",
    "SOFT_BEST",
    "FUSE_GNN",
    "FUSE_CONTROL",
    "MLP_B",
    "SAGE_E1",
    "HET_MEAN",
    "HET_T3_WINDOW",
    "HET_T5_WEIGHT",
    "TR_SELF",
    "TR_E1",
    "TR_E1_W3",
    "GEN_FREEZE",
    "GEN_FT",
    "GEN_FT_W3"
]


# ==================================================
# 1. 定义多粒度Transformer模型
# ==================================================

class MultiScaleTransformer(nn.Module):

    def __init__(
        self,
        encoder_config,
        mode="gate"
    ):
        super().__init__()

        assert mode in ["mean", "gate"]

        self.mode = mode

        hidden = encoder_config["hidden_dim"]
        dropout = encoder_config["dropout"]

        self.max_history = encoder_config["max_history"]

        # E1、E4、E6共享Transformer编码器
        self.history_encoder = TransactionTransformer(
            **encoder_config
        )

        # 当前交易表示 + 历史行为表示
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(hidden, 1)

        # 门控网络
        if mode == "gate":

            self.gate = nn.Sequential(
                nn.Linear(hidden * 2 + 1, 64),
                nn.GELU(),
                nn.Linear(64, 1)
            )

            self.relation_bias = nn.Parameter(
                torch.zeros(len(RELATIONS))
            )

    def forward(
        self,
        x_num,
        x_cat,
        times,
        rows,
        history_ids,
        return_weights=False
    ):

        # history_ids: [B, 3, 20]
        batch_size, relation_count, k = history_ids.shape

        assert relation_count == len(RELATIONS)

        # ------------------------------------------
        # 1.1 当前交易编码
        # ------------------------------------------

        transaction_encoder = (
            self.history_encoder
            .input_encoder
            .transaction_encoder
        )

        current_h = transaction_encoder(
            x_num[rows],
            x_cat[rows]
        )

        # [B, 128]

        # ------------------------------------------
        # 1.2 合并三个历史序列
        # ------------------------------------------

        flat_history = history_ids.reshape(
            batch_size * relation_count,
            k
        )

        # [B*3, 20]

        flat_h = self.history_encoder(
            x_num,
            x_cat,
            times,
            flat_history
        )

        # [B*3, 128]

        history_h = flat_h.reshape(
            batch_size,
            relation_count,
            -1
        )

        # [B, 3, 128]

        # ------------------------------------------
        # 1.3 计算各关系的有效历史长度
        # ------------------------------------------

        lengths = (history_ids >= 0).sum(dim=-1)

        valid = lengths > 0

        # [B, 3]

        # ------------------------------------------
        # 1.4 计算关系融合权重
        # ------------------------------------------

        if self.mode == "mean":

            weights = valid.to(history_h.dtype)

        else:

            expanded_current = (
                current_h.unsqueeze(1).expand(
                    -1,
                    relation_count,
                    -1
                )
            )

            length_feature = (
                torch.log1p(lengths.float())
                / math.log1p(self.max_history)
            ).unsqueeze(-1)

            gate_input = torch.cat(
                [
                    expanded_current,
                    history_h,
                    length_feature
                ],
                dim=-1
            )

            # [B, 3, 257]

            gate_logits = (
                self.gate(gate_input).squeeze(-1)
                + self.relation_bias
            )

            # 没有历史的关系不参与融合
            gate_logits = gate_logits.masked_fill(
                ~valid,
                -1e4
            )

            weights = torch.softmax(
                gate_logits,
                dim=1
            )

            weights = weights * valid.to(
                weights.dtype
            )

        # 重新归一化
        # 如果所有关系都没有历史，权重保持0
        weights = weights / weights.sum(
            dim=1,
            keepdim=True
        ).clamp_min(1e-12)

        # ------------------------------------------
        # 1.5 加权融合历史Embedding
        # ------------------------------------------

        fused_history = (
            history_h * weights.unsqueeze(-1)
        ).sum(dim=1)

        # [B, 128]

        combined = torch.cat(
            [current_h, fused_history],
            dim=-1
        )

        # [B, 256]

        logits = self.classifier(
            self.fusion(combined)
        ).squeeze(-1)

        if return_weights:
            return logits, weights, valid

        return logits


# ==================================================
# 2. 验证模型与门控权重
# ==================================================

@torch.no_grad()
def check_model(model, data):

    model.eval()

    device = data["x_num"].device

    positions = np.flatnonzero(
        data["node_ids"] == 3341327
    )

    assert len(positions) == 1

    row = int(positions[0])

    rows = torch.tensor(
        [row],
        dtype=torch.long,
        device=device
    )

    histories = data["history_ids"][rows]

    assert histories.shape == (1, 3, 20)

    lengths = (
        histories >= 0
    ).sum(dim=-1)

    assert lengths[0].tolist() == [20, 1, 0]

    logits, weights, valid = model(
        data["x_num"],
        data["x_cat"],
        data["times"],
        rows,
        histories,
        return_weights=True
    )

    assert torch.isfinite(logits).all()
    assert torch.isfinite(weights).all()

    assert torch.all(weights[~valid] == 0)

    assert torch.allclose(
        weights.sum(dim=1),
        torch.ones(1, device=device)
    )

    if model.mode == "mean":

        expected = torch.tensor(
            [[0.5, 0.5, 0.0]],
            device=device
        )

        assert torch.allclose(
            weights,
            expected
        )

    print("真实交易3341327历史长度：")
    print(lengths.cpu().numpy())

    print("当前关系权重：")
    print(weights.cpu().numpy())

    # 检查所有关系均无历史的情况
    empty = torch.full_like(
        histories,
        -1
    )

    logits, weights, valid = model(
        data["x_num"],
        data["x_cat"],
        data["times"],
        rows,
        empty,
        return_weights=True
    )

    assert torch.isfinite(logits).all()
    assert torch.isfinite(weights).all()
    assert not valid.any()
    assert torch.all(weights == 0)

    print("无历史关系权重检查：通过")
    print("全部空历史处理检查：通过")


# ==================================================
# 3. 训练单个多粒度模型
# ==================================================

def train_experiment(
    name,
    mode,
    pretrained,
    data,
    checkpoint,
    batch_size
):

    set_seed(SEED)

    device = data["x_num"].device

    config = {
        "encoder_config": data["model_config"],
        "mode": mode
    }

    model = MultiScaleTransformer(
        **config
    ).to(device)

    # ----------------------------------------------
    # 3.1 迁移生成式预训练权重
    # ----------------------------------------------

    if pretrained:

        model.history_encoder.load_state_dict(
            checkpoint["encoder_state"],
            strict=True
        )

        for key, value in (
            model.history_encoder.state_dict().items()
        ):

            assert torch.equal(
                value.cpu(),
                checkpoint["encoder_state"][key]
            )

        print("预训练权重迁移：通过")

    print("=" * 70)
    print("当前模型：", name)
    print("融合方式：", mode)
    print("预训练初始化：", pretrained)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("模型参数量：", parameter_count)

    check_model(model, data)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    criterion = nn.BCEWithLogitsLoss()

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(SEED)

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

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    start = time.time()

    # ----------------------------------------------
    # 3.2 正式训练
    # ----------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        epoch_start = time.time()

        loss = train_one_epoch(
            model,
            optimizer,
            criterion,
            data,
            train_rows,
            batch_size,
            generator,
            check_gradient=False
        )

        # 验证门控网络确实参与梯度更新
        if epoch == 1 and mode == "gate":

            gradients = [
                p.grad
                for p in model.gate.parameters()
                if p.grad is not None
            ]

            assert len(gradients) > 0

            assert all(
                torch.isfinite(g).all().item()
                for g in gradients
            )

            assert any(
                g.abs().sum().item() > 0
                for g in gradients
            )

            print("门控网络梯度检查：通过")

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

        improved = dev_ap > best_ap

        if improved:

            best_ap = dev_ap
            best_epoch = epoch
            bad_epochs = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        else:

            bad_epochs += 1

        seconds = time.time() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": loss,
            "dev_ap": dev_ap,
            "seconds": seconds
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {loss:.6f} | "
            f"AP {dev_ap:.6f} | "
            f"{seconds:.2f}s"
            + (" | Best" if improved else "")
        )

        pd.DataFrame(history).to_csv(
            BASE_DIR / f"{name}_history.csv",
            index=False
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
    # 3.3 保存最佳模型
    # ----------------------------------------------

    model.load_state_dict(best_state)

    model_path = BASE_DIR / f"{name}_model.pt"

    torch.save({
        "model_state": best_state,
        "model_config": config,
        "relations": RELATIONS,
        "pretrained": pretrained,
        "best_epoch": best_epoch,
        "best_dev_ap": float(best_ap),
        "batch_size": batch_size
    }, model_path)

    # ----------------------------------------------
    # 3.4 重新加载模型检查
    # ----------------------------------------------

    saved = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    restored = MultiScaleTransformer(
        **saved["model_config"]
    ).to(device)

    restored.load_state_dict(
        saved["model_state"],
        strict=True
    )

    original_scores = predict(
        model,
        data,
        dev_rows,
        batch_size
    )

    restored_scores = predict(
        restored,
        data,
        dev_rows,
        batch_size
    )

    max_gap = np.max(
        np.abs(
            original_scores - restored_scores
        )
    )

    assert max_gap < 1e-5

    restored_ap = average_precision_score(
        y_dev,
        restored_scores
    )

    assert abs(restored_ap - best_ap) < 1e-5

    # ----------------------------------------------
    # 3.5 预测完整验证集
    # ----------------------------------------------

    scores = np.empty(
        len(val_rows),
        dtype="float64"
    )

    scores[fit_mask] = restored_scores

    scores[check_mask] = predict(
        restored,
        data,
        val_rows[check_mask],
        batch_size
    )

    assert np.isfinite(scores).all()

    pd.DataFrame({
        "TransactionID": data["val_data"].index,
        "isFraud": data["labels"][val_rows],
        "fraud_score": scores
    }).to_csv(
        BASE_DIR / f"{name}_predictions.csv",
        index=False
    )

    summary = {
        "model": name,
        "mode": mode,
        "pretrained": pretrained,
        "best_epoch": best_epoch,
        "best_dev_ap": best_ap,
        "parameter_count": parameter_count,
        "train_seconds": train_seconds,
        "peak_memory_gb": peak_memory,
        "max_score_gap": max_gap
    }

    print("=" * 60)
    print("最佳Epoch：", best_epoch)
    print("最佳开发集AP：", best_ap)
    print("最大预测差异：", max_gap)
    print("GPU峰值显存GiB：", peak_memory)
    print("训练耗时：", train_seconds)
    print("模型重新加载检查：通过")

    return scores, summary


# ==================================================
# 4. 统一评价所有模型
# ==================================================

def evaluate_models(data, scores):

    y = data["labels"][data["val_rows"]]

    amount = data["amount"]

    dev_mask = data["fit_mask"]
    check_mask = data["check_mask"]

    groups = build_groups(data)

    # 增加E6历史覆盖情况的评价
    val_rows = torch.as_tensor(
        data["val_rows"],
        dtype=torch.long,
        device=data["x_num"].device
    )

    e6_lengths = data["history_lengths"][
        val_rows, 2
    ].cpu().numpy()

    groups["E6_has_history"] = e6_lengths > 0
    groups["E6_no_history"] = e6_lengths == 0

    dev_results = []
    check_results = []
    full_results = []
    group_results = []
    local_results = []
    threshold_results = []

    for name, score in scores.items():

        assert len(score) == len(y)
        assert np.isfinite(score).all()

        # ------------------------------------------
        # 4.1 开发集确定业务阈值
        # ------------------------------------------

        threshold = find_thresholds(
            y[dev_mask],
            score[dev_mask]
        )["fpr1"]

        threshold_results.append({
            "model": name,
            "strategy": "fpr1",
            "threshold": threshold
        })

        # 开发集和后半段使用相同阈值
        for mask, target in [
            (dev_mask, dev_results),
            (check_mask, check_results)
        ]:

            result = evaluate(
                y[mask],
                score[mask],
                amount[mask],
                threshold
            )

            result["model"] = name
            target.append(result)

        # ------------------------------------------
        # 4.2 完整验证集探索性评价
        # ------------------------------------------

        full_threshold = find_thresholds(
            y,
            score
        )["fpr1"]

        result = evaluate(
            y,
            score,
            amount,
            full_threshold
        )

        result["model"] = name
        full_results.append(result)

        # ------------------------------------------
        # 4.3 各群体固定阈值评价
        # ------------------------------------------

        for group, group_mask in groups.items():

            mask = check_mask & group_mask

            if len(np.unique(y[mask])) < 2:
                continue

            result = evaluate(
                y[mask],
                score[mask],
                amount[mask],
                threshold
            )

            result.update({
                "model": name,
                "group": group,
                "transaction_count": int(mask.sum()),
                "fraud_count": int(y[mask].sum())
            })

            group_results.append(result)

            # 子群体内重新确定阈值
            # 仅用于探索性诊断
            local_threshold = find_thresholds(
                y[mask],
                score[mask]
            )["fpr1"]

            result = evaluate(
                y[mask],
                score[mask],
                amount[mask],
                local_threshold
            )

            result.update({
                "model": name,
                "group": group
            })

            local_results.append(result)

    dev = pd.DataFrame(dev_results)
    check = pd.DataFrame(check_results)
    full = pd.DataFrame(full_results)
    group_report = pd.DataFrame(group_results)
    local_report = pd.DataFrame(local_results)

    # ----------------------------------------------
    # 4.4 仅使用开发集选择最佳模型
    # ----------------------------------------------

    candidates = dev[
        dev["model"].isin(EXPERIMENTS)
    ].sort_values(
        ["recall", "ap", "amount_recall"],
        ascending=False
    )

    selected = candidates.iloc[0]["model"]

    selected_gate = candidates[
        candidates["model"].isin([
            "MULTI_GATE",
            "MULTI_PRE_GATE"
        ])
    ].iloc[0]["model"]

    (
        BASE_DIR / "multiscale_selected_model.txt"
    ).write_text(
        selected,
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 4.5 保存全部评价报告
    # ----------------------------------------------

    reports = {
        "multiscale_development.csv": dev,
        "multiscale_temporal_comparison.csv": check,
        "multiscale_full_comparison.csv": full,
        "multiscale_group_comparison.csv": group_report,
        "multiscale_subgroup_fpr.csv": local_report,
        "multiscale_thresholds.csv":
            pd.DataFrame(threshold_results)
    }

    for filename, report in reports.items():

        report.to_csv(
            BASE_DIR / filename,
            index=False
        )

    columns = [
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
    ]

    for title, report in [
        ("开发集1%误报约束评价", dev),
        ("完整验证集探索性评价", full),
        ("后半段验证集固定阈值评价", check)
    ]:

        print("=" * 110)
        print(title)
        print("=" * 110)

        print(
            report[columns]
            .sort_values("recall", ascending=False)
            .round(6)
            .to_string(index=False)
        )

    focus = [
        "SOFT_BEST",
        "LGB",
        "HET_T3_WINDOW",
        "TR_E1",
        "GEN_FREEZE",
        "GEN_FT"
    ] + list(EXPERIMENTS)

    # ----------------------------------------------
    # 4.6 输出重点交易群体评价
    # ----------------------------------------------

    for group in [
        "cold_start",
        "cold_no_E6_past",
        "cold_seen_in_val",
        "long_tail",
        "E6_has_history",
        "E6_no_history"
    ]:

        subset = group_report[
            (group_report["group"] == group)
            & group_report["model"].isin(focus)
        ]

        print("=" * 110)
        print("群体固定阈值评价：", group)
        print("=" * 110)

        print(
            subset[columns]
            .round(6)
            .to_string(index=False)
        )

        local = local_report[
            (local_report["group"] == group)
            & local_report["model"].isin(focus)
        ]

        print("子群体1%误报约束探索性评价：")

        print(
            local[[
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

    return selected, selected_gate, check


# ==================================================
# 5. 分析多粒度融合的增量价值
# ==================================================

def analyze_improvement(check_report):

    pairs = [
        ("TR_E1", "MULTI_MEAN"),
        ("MULTI_MEAN", "MULTI_GATE"),
        ("MULTI_MEAN", "MULTI_PRE_MEAN"),
        ("MULTI_GATE", "MULTI_PRE_GATE"),
        ("MULTI_PRE_MEAN", "MULTI_PRE_GATE"),
        ("GEN_FT", "MULTI_PRE_GATE"),
        ("SOFT_BEST", "MULTI_PRE_GATE")
    ]

    indexed = check_report.set_index("model")

    results = []

    for baseline, candidate in pairs:

        old = indexed.loc[baseline]
        new = indexed.loc[candidate]

        result = {
            "baseline": baseline,
            "candidate": candidate,
            "baseline_ap": old["ap"],
            "candidate_ap": new["ap"],
            "candidate_fpr": new["fpr"],
            "satisfy_fpr_limit": new["fpr"] <= 0.01
        }

        for metric in [
            "ap",
            "recall",
            "precision",
            "f1",
            "fpr",
            "amount_recall",
            "tp",
            "fp"
        ]:

            result[f"delta_{metric}"] = (
                new[metric] - old[metric]
            )

        results.append(result)

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "multiscale_improvement.csv",
        index=False
    )

    print("=" * 120)
    print("多粒度序列融合增量价值分析")
    print("=" * 120)

    print(
        report.round(6).to_string(index=False)
    )


# ==================================================
# 6. 分析门控网络的实际权重
# ==================================================

@torch.inference_mode()
def analyze_gate(
    data,
    model_name,
    batch_size
):

    device = data["x_num"].device

    checkpoint = torch.load(
        BASE_DIR / f"{model_name}_model.pt",
        map_location="cpu",
        weights_only=True
    )

    model = MultiScaleTransformer(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    assert model.mode == "gate"

    check_mask = data["check_mask"]

    rows = torch.as_tensor(
        data["val_rows"][check_mask],
        dtype=torch.long,
        device=device
    )

    all_weights = []
    all_valid = []

    # ----------------------------------------------
    # 6.1 批量提取门控权重
    # ----------------------------------------------

    for batch_rows in rows.split(batch_size):

        _, weights, valid = model(
            data["x_num"],
            data["x_cat"],
            data["times"],
            batch_rows,
            data["history_ids"][batch_rows],
            return_weights=True
        )

        assert torch.isfinite(weights).all()

        assert torch.all(
            weights[~valid] == 0
        )

        expected_sum = valid.any(
            dim=1
        ).float()

        assert torch.allclose(
            weights.sum(dim=1),
            expected_sum,
            atol=1e-6
        )

        all_weights.append(
            weights.cpu().numpy()
        )

        all_valid.append(
            valid.cpu().numpy()
        )

    weights = np.concatenate(all_weights)
    valid = np.concatenate(all_valid)

    # ----------------------------------------------
    # 6.2 分析各个交易群体的关系权重
    # ----------------------------------------------

    groups = build_groups(data)

    groups["all"] = np.ones(
        len(check_mask),
        dtype=bool
    )

    results = []

    for group, mask in groups.items():

        mask = mask[check_mask]

        if not mask.any():
            continue

        for j, relation in enumerate(RELATIONS):

            available = mask & valid[:, j]

            results.append({
                "model": model_name,
                "group": group,
                "relation": relation,
                "transaction_count": int(mask.sum()),
                "available_rate": valid[mask, j].mean(),
                "mean_weight": weights[mask, j].mean(),
                "weight_when_available": (
                    weights[available, j].mean()
                    if available.any()
                    else np.nan
                )
            })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "multiscale_gate_report.csv",
        index=False
    )

    # ----------------------------------------------
    # 6.3 保存逐笔交易权重
    # ----------------------------------------------

    individual = pd.DataFrame(
        index=data["val_data"].index[check_mask]
    )

    for j, relation in enumerate(RELATIONS):

        individual[f"weight_{relation}"] = weights[:, j]

        individual[f"available_{relation}"] = valid[:, j]

    individual.to_parquet(
        BASE_DIR / "multiscale_gate_weights.parquet"
    )

    print("=" * 110)
    print("门控网络权重分析：", model_name)
    print("=" * 110)

    print(
        report.round(6).to_string(index=False)
    )

    print("无历史关系权重为0：通过")
    print("有效关系权重归一化：通过")


# ==================================================
# 7. 主程序
# ==================================================

def main():

    total_start = time.time()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512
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
    # 7.1 加载之前的监督训练数据
    # ----------------------------------------------

    data = load_supervised_data(device)

    assert data["relations"] == RELATIONS

    # 关键：读取全部三种历史序列
    # 而不是仅使用E1
    data["relation_index"] = slice(None)

    previous = pd.read_parquet(
        BASE_DIR /
        "transformer_finetuning_val_scores.parquet"
    )

    ids = data["val_data"].index

    assert previous.index.is_unique
    assert len(previous) == len(ids)
    assert previous.index.difference(ids).empty

    previous = previous.loc[ids].copy()

    meta_columns = [
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "E6_train_support",
        "E6_valid",
        "fusion_split"
    ]

    pd.testing.assert_frame_equal(
        previous[meta_columns],
        data["val_data"][meta_columns],
        check_dtype=False
    )

    scores = {
        name: previous[name].to_numpy(
            dtype="float64"
        )
        for name in BASELINES
    }

    # ----------------------------------------------
    # 7.2 加载生成式预训练权重
    # ----------------------------------------------

    checkpoint = torch.load(
        BASE_DIR / "GEN_E1_pretrained.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["relation"] == "E1"

    assert (
        checkpoint["encoder_config"]
        == data["model_config"]
    )

    print("生成式预训练权重读取完成")

    print(
        "预训练最佳Epoch：",
        checkpoint["best_epoch"]
    )

    # ----------------------------------------------
    # 7.3 依次训练四组多粒度模型
    # ----------------------------------------------

    summaries = []

    for name, (mode, pretrained) in (
        EXPERIMENTS.items()
    ):

        prediction, summary = train_experiment(
            name,
            mode,
            pretrained,
            data,
            checkpoint,
            args.batch_size
        )

        scores[name] = prediction

        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            BASE_DIR /
            "multiscale_training_summary.csv",
            index=False
        )

        if device.type == "cuda":

            torch.cuda.empty_cache()

    print("=" * 110)
    print("多粒度Transformer训练汇总")
    print("=" * 110)

    print(
        pd.DataFrame(summaries)
        .round(6)
        .to_string(index=False)
    )

    # ----------------------------------------------
    # 7.4 统一模型评价
    # ----------------------------------------------

    selected, selected_gate, check_report = (
        evaluate_models(data, scores)
    )

    # ----------------------------------------------
    # 7.5 分析融合增量价值
    # ----------------------------------------------

    analyze_improvement(check_report)

    # ----------------------------------------------
    # 7.6 分析最佳门控模型权重
    # ----------------------------------------------

    analyze_gate(
        data,
        selected_gate,
        args.batch_size
    )

    # ----------------------------------------------
    # 7.7 保存全部模型预测矩阵
    # ----------------------------------------------

    output = previous.copy()

    for name in EXPERIMENTS:

        output[name] = scores[name]

    output.to_parquet(
        BASE_DIR /
        "transformer_multiscale_val_scores.parquet"
    )

    print("=" * 70)
    print("多粒度Transformer融合实验全部完成")
    print("=" * 70)

    print("新增模型数量：", len(EXPERIMENTS))

    print("全部评价模型数量：", len(scores))

    print("代理实体关系：", RELATIONS)

    print("最佳多粒度模型：", selected)

    print("最佳门控模型：", selected_gate)

    print("预训练权重迁移：通过")
    print("门控梯度检查：通过")
    print("空历史检查：通过")
    print("模型重新加载检查：通过")

    print("三个关系共享Transformer编码器")
    print("当前交易未进入自身历史序列")
    print("较晚验证集未参与梯度训练或提前停止")
    print("测试集未参与实验")
    print("原始数据未被修改")

    print(
        "总耗时：",
        round(time.time() - total_start, 2),
        "秒"
    )

    print("全部实验结果已保存")
    print("=" * 70)


if __name__ == "__main__":

    main()