import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.nn.utils import parametrize
from sklearn.metrics import average_precision_score

from transformer_discriminative_baseline import (
    FraudTransformer, load_supervised_data
)
from gnn_mlp_baseline import set_seed

from hard_expert_freeze import (
    load_expert_dataset,
    load_validation,
    forward_batch,
    predict,
    budget_threshold,
    classification_metrics
)

BASE = Path(__file__).resolve().parent

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 20
PATIENCE = 3
RANK = 8
ALPHA = 16

EXPERIMENTS = {
    "RANDOM_LORA": ("random", "lora"),
    "HARD_LORA": ("hard", "lora"),
    "RANDOM_FT": ("random", "full"),
    "HARD_FT": ("hard", "full")
}


# 1. 定义LoRA低秩权重增量

class LoRAWeight(nn.Module):
    def __init__(self, weight, rank=8, alpha=16):
        super().__init__()
        out_dim, in_dim = weight.shape

        self.A = nn.Parameter(
            weight.new_empty(rank, in_dim)
        )
        self.B = nn.Parameter(
            weight.new_zeros(out_dim, rank)
        )

        nn.init.kaiming_uniform_(
            self.A, a=math.sqrt(5)
        )

        self.scale = alpha / rank

    def forward(self, weight):
        return weight + self.scale * (self.B @ self.A)


# 2. 构建专家模型

def build_model(data, checkpoint, mode):
    config = {
        "encoder_config": data["model_config"],
        "use_history": True
    }

    model = FraudTransformer(**config).to(
        data["x_num"].device
    )

    model.history_encoder.load_state_dict(
        checkpoint["encoder_state"], strict=True
    )

    adapted_layers = []

    if mode == "lora":
        # 冻结全部原始编码器参数
        model.history_encoder.requires_grad_(False)

        # 只对Transformer前馈网络加入LoRA
        for layer in model.history_encoder.transformer.layers:
            for linear in [layer.linear1, layer.linear2]:
                parametrize.register_parametrization(
                    linear,
                    "weight",
                    LoRAWeight(linear.weight, RANK, ALPHA)
                )
                adapted_layers.append(linear)

                assert not (
                    linear.parametrizations.weight.original
                    .requires_grad
                )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("微调模式：", mode)
    print("LoRA适配层数：", len(adapted_layers))
    print("总参数量：", total)
    print("可训练参数：", trainable)

    return model, config, adapted_layers, trainable


# 3. 训练单个专家

def train_expert(name, dataset_type, mode,
                 data, checkpoint, val):

    set_seed(SEED)
    start = time.time()

    print("\n" + "=" * 65)
    print("当前专家：", name)

    rows, y_train, _ = load_expert_dataset(
        data, dataset_type, False
    )

    model, config, adapted, trainable = build_model(
        data, checkpoint, mode
    )

    encoder_params = [
        p for p in model.history_encoder.parameters()
        if p.requires_grad
    ]

    head_params = (
        list(model.fusion.parameters())
        + list(model.classifier.parameters())
    )

    optimizer = torch.optim.AdamW([
        {
            "params": encoder_params,
            "lr": 0.0005 if mode == "lora" else 0.0001
        },
        {
            "params": head_params,
            "lr": 0.0005
        }
    ], weight_decay=0.001)

    criterion = nn.BCEWithLogitsLoss()

    residual_dev = val["dev"] & ~val["base_alert"]
    dev_rows = data["val_rows"][residual_dev]
    y_dev = val["y"][residual_dev]

    best_ap = -np.inf
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0

        permutation = torch.randperm(
            len(rows), device=rows.device
        )

        for index in permutation.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)

            logits = forward_batch(
                model, data, rows[index]
            )
            loss = criterion(logits, y_train[index])

            assert torch.isfinite(loss).item()

            loss.backward()

            nn.utils.clip_grad_norm_(
                [p for p in model.parameters()
                 if p.requires_grad], 5.0
            )

            optimizer.step()
            total_loss += loss.item() * len(index)

        dev_scores = predict(model, data, dev_rows)
        dev_ap = average_precision_score(y_dev, dev_scores)
        train_loss = total_loss / len(rows)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_residual_ap": dev_ap
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {train_loss:.6f} | "
            f"Residual AP {dev_ap:.6f}"
        )

        if dev_ap > best_ap:
            best_ap = dev_ap
            best_epoch = epoch
            bad_epochs = 0

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            bad_epochs += 1

        if bad_epochs >= PATIENCE:
            print("触发提前停止")
            break

    assert best_state is not None
    model.load_state_dict(best_state)

    scores_before = predict(model, data, data["val_rows"])

    # 保存训练时的LoRA适配权重
    if mode == "lora":
        torch.save({
            "model_state": best_state,
            "model_config": config,
            "rank": RANK,
            "alpha": ALPHA
        }, BASE / f"{name}_adapter.pt")

        # 将LoRA增量合并到普通权重矩阵
        for linear in adapted:
            parametrize.remove_parametrizations(
                linear, "weight", leave_parametrized=True
            )

    scores_after = predict(model, data, data["val_rows"])

    merge_gap = np.max(
        np.abs(scores_before - scores_after)
    )
    assert merge_gap < 1e-5

    model_path = BASE / f"{name}_model.pt"

    torch.save({
        "model_state": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "model_config": config,
        "mode": mode,
        "dataset_type": dataset_type,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": float(best_ap)
    }, model_path)

    # 验证最终模型能够正常加载
    restored = FraudTransformer(**config).to(rows.device)

    saved = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    restored.load_state_dict(
        saved["model_state"], strict=True
    )

    restored_scores = predict(
        restored, data, data["val_rows"]
    )

    reload_gap = np.max(
        np.abs(restored_scores - scores_after)
    )

    assert reload_gap < 1e-5

    pd.DataFrame(history).to_csv(
        BASE / f"{name}_history.csv", index=False
    )

    summary = {
        "model": name,
        "dataset_type": dataset_type,
        "mode": mode,
        "trainable_params": trainable,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": best_ap,
        "merge_gap": merge_gap,
        "reload_gap": reload_gap,
        "seconds": time.time() - start
    }

    print("最佳Epoch：", best_epoch)
    print("最佳Residual AP：", best_ap)
    print("LoRA合并及模型重载检查：通过")

    return restored_scores, summary


# 4. 公平评价所有专家和原模型

def evaluate_all(val, scores):
    y = val["y"]
    amount = val["amount"]
    base = val["base_alert"]
    residual_dev = val["dev"] & ~base

    reports = []
    thresholds = []

    # 所有第二阶段模型使用相同误报预算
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

    # 加入原来的SOFT_BEST作为对照
    for name, pred in [
        ("SOFT_BEST_ORIGINAL", val["original_alert"]),
        ("SOFT_BEST_STAGE1", base)
    ]:
        for split in ["dev", "check"]:
            mask = val[split]

            result = classification_metrics(
                y[mask], pred[mask], amount[mask]
            )
            result.update({"model": name, "split": split})
            reports.append(result)

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "hard_expert_lora_comparison.csv",
        index=False
    )

    pd.DataFrame(thresholds).to_csv(
        BASE / "hard_expert_lora_thresholds.csv",
        index=False
    )

    columns = [
        "model", "recall", "precision", "fpr",
        "f1", "amount_recall", "tp", "fp",
        "residual_ap", "extra_tp", "extra_fp",
        "hard4_recovered", "hard4_recovery_rate"
    ]

    for split in ["dev", "check"]:
        print("\n" + "=" * 110)
        print("评价区间：", split)

        print(
            report.loc[report["split"] == split, columns]
            .round(6).to_string(index=False)
        )

    # 只根据开发集选择最佳方案
    dev = report[report["split"] == "dev"]

    selected = dev.sort_values(
        ["recall", "precision", "amount_recall"],
        ascending=False
    ).iloc[0]["model"]

    (BASE / "hard_expert_lora_selected.txt").write_text(
        selected, encoding="utf-8"
    )

    print("\n开发集最佳方案：", selected)

    return report


# 5. 主程序

def main():
    start = time.time()

    assert torch.cuda.is_available()

    device = torch.device("cuda")
    torch.set_num_threads(10)

    # 避免Transformer快速推理路径干扰LoRA对照
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    data = load_supervised_data(device)

    checkpoint = torch.load(
        BASE / "GEN_E1_pretrained.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["encoder_config"] == data["model_config"]

    val = load_validation(data)

    # 读取上一节训练完成的三个冻结专家
    previous = pd.read_parquet(
        BASE / "hard_expert_freeze_val_scores.parquet"
    )

    ids = val["previous"].index

    assert previous.index.is_unique
    assert len(previous) == len(ids)
    assert previous.index.difference(ids).empty

    previous = previous.loc[ids].copy()

    pd.testing.assert_frame_equal(
        previous[["isFraud", "TransactionDT", "TransactionAmt"]],
        val["previous"][["isFraud", "TransactionDT", "TransactionAmt"]],
        check_dtype=False
    )

    scores = {}

    for name in [
        "RANDOM_FREEZE",
        "HARD_FREEZE",
        "HARD_WEIGHT_FREEZE"
    ]:
        scores[name] = previous[name].to_numpy(
            dtype=np.float64
        )

    # 新增第二阶段对照：不训练专家，直接复用已有模型
    for name, source in [
        ("SOFT_RESCAN", "SOFT_BEST"),
        ("GNN_RESCAN", "HET_T3_WINDOW"),
        ("GEN_FT_RESCAN", "GEN_FT")
    ]:
        scores[name] = previous[source].to_numpy(
            dtype=np.float64
        )

    summaries = []

    for name, (dataset_type, mode) in EXPERIMENTS.items():
        score, summary = train_expert(
            name, dataset_type, mode,
            data, checkpoint, val
        )

        scores[name] = score
        previous[name] = score
        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            BASE / "hard_expert_lora_training_summary.csv",
            index=False
        )

        torch.cuda.empty_cache()

    evaluate_all(val, scores)

    previous.to_parquet(
        BASE / "hard_expert_lora_val_scores.parquet"
    )

    print("\n" + "=" * 80)
    print("LoRA与全参数困难专家实验完成")

    print(
        pd.DataFrame(summaries)
        .round(6).to_string(index=False)
    )

    print("每组监督训练样本：4000")
    print("原始训练集与验证集严格隔离")
    print("仅开发集参与Epoch及阈值选择")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果已保存")


if __name__ == "__main__":
    main()