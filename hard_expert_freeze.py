import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score

from transformer_discriminative_baseline import (
    FraudTransformer, load_supervised_data
)
from gnn_mlp_baseline import set_seed, find_thresholds

BASE = Path(__file__).resolve().parent

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 20
PATIENCE = 3
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.001

EXPERIMENTS = {
    "RANDOM_FREEZE": ("random", False),
    "HARD_FREEZE": ("hard", False),
    "HARD_WEIGHT_FREEZE": ("hard", True)
}


# 1. 加载4000笔专项训练样本

def load_expert_dataset(data, dataset_type, weighted):
    path = BASE / f"{dataset_type}_expert_train_4000.parquet"
    sample = pd.read_parquet(path)

    assert len(sample) == 4000
    assert sample.index.is_unique
    assert sample["isFraud"].sum() == 1000
    assert sample["allowed_for_expert_training"].all()

    rows = pd.Index(data["node_ids"]).get_indexer(sample.index)

    assert (rows >= 0).all()
    assert np.isin(rows, data["train_rows"]).all()
    assert not np.isin(rows, data["val_rows"]).any()

    y = data["labels"][rows]

    assert np.array_equal(y, sample["isFraud"].to_numpy())

    weights = np.ones(len(rows), dtype=np.float32)

    if weighted:
        positive = y == 1
        extreme = positive & (sample["miss_count"].to_numpy() == 4)

        weights[extreme] = 2.0

        # 类别内部权重归一化
        weights[positive] /= weights[positive].mean()

    assert np.isclose(weights[y == 1].mean(), 1.0)
    assert np.isclose(weights[y == 0].mean(), 1.0)

    device = data["x_num"].device

    print("训练样本数量：", len(rows))
    print("欺诈样本数量：", y.sum())
    print("权重分布：", np.unique(weights, return_counts=True))
    print("训练与验证集隔离检查：通过")

    return (
        torch.as_tensor(rows, dtype=torch.long, device=device),
        torch.as_tensor(y, dtype=torch.float32, device=device),
        torch.as_tensor(weights, device=device)
    )


# 2. 构建冻结编码器的Transformer专家

def build_model(data, checkpoint):
    config = {
        "encoder_config": data["model_config"],
        "use_history": True
    }

    model = FraudTransformer(**config).to(data["x_num"].device)

    model.history_encoder.load_state_dict(
        checkpoint["encoder_state"], strict=True
    )

    for parameter in model.history_encoder.parameters():
        parameter.requires_grad = False

    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("总参数量：", total)
    print("可训练参数量：", trainable)
    print("冻结比例：", round(1 - trainable / total, 6))

    return model, config


def forward_batch(model, data, rows):
    return model(
        data["x_num"],
        data["x_cat"],
        data["times"],
        rows,
        data["history_ids"][rows, 0, :]
    )


@torch.inference_mode()
def predict(model, data, rows):
    model.eval()

    device = data["x_num"].device
    rows = torch.as_tensor(rows, dtype=torch.long, device=device)

    result = []

    for batch in rows.split(512):
        logits = forward_batch(model, data, batch)
        result.append(torch.sigmoid(logits).cpu().numpy())

    result = np.concatenate(result).astype(np.float64)

    assert np.isfinite(result).all()

    return result


# 3. 根据正常交易误报预算确定阈值

def budget_threshold(y, scores, budget):
    negative = np.asarray(scores[y == 0], dtype=np.float64)

    assert len(negative) > 0
    assert budget >= 0

    if budget >= len(negative):
        return -np.inf

    # 排除第budget+1高的正常样本评分
    position = len(negative) - budget - 1
    boundary = np.partition(negative, position)[position]

    threshold = np.nextafter(boundary, np.inf)

    assert (negative >= threshold).sum() <= budget

    return float(threshold)


# 4. 加载原有模型的验证集结果

def load_validation(data):
    previous = pd.read_parquet(
        BASE / "transformer_multiscale_val_scores.parquet"
    )

    ids = data["val_data"].index

    assert previous.index.is_unique
    assert previous.index.difference(ids).empty

    previous = previous.loc[ids].copy()

    y = data["labels"][data["val_rows"]]
    amount = np.asarray(data["amount"])

    dev = np.asarray(data["fit_mask"], dtype=bool)
    check = np.asarray(data["check_mask"], dtype=bool)

    assert np.array_equal(y, previous["isFraud"].to_numpy())
    assert np.array_equal(amount, previous["TransactionAmt"].to_numpy())
    assert np.all(dev ^ check)

    assert dev.sum() == 59054
    assert check.sum() == 59054

    base_scores = previous["SOFT_BEST"].to_numpy(dtype=np.float64)

    # 原来的SOFT_BEST阈值：开发集1%误报约束
    original_threshold = find_thresholds(
        y[dev], base_scores[dev]
    )["fpr1"]

    normal_count = int((y[dev] == 0).sum())
    total_budget = int(np.floor(normal_count * 0.01))
    stage1_budget = int(np.floor(normal_count * 0.008))

    # 为第二阶段专家预留误报预算
    base_threshold = budget_threshold(
        y[dev], base_scores[dev], stage1_budget
    )

    base_alert = base_scores >= base_threshold
    original_alert = base_scores >= original_threshold

    used_budget = int((dev & (y == 0) & base_alert).sum())
    remaining_budget = total_budget - used_budget

    # 验证集四模型共同漏报诊断
    models = ["LGB", "CAT_D", "HET_T3_WINDOW", "TR_E1"]

    alerts = []

    for name in models:
        scores = previous[name].to_numpy(dtype=np.float64)

        threshold = find_thresholds(
            y[dev], scores[dev]
        )["fpr1"]

        alerts.append(scores >= threshold)

    hard4 = (y == 1) & ~np.column_stack(alerts).any(axis=1)

    print("第一阶段阈值：", base_threshold)
    print("开发集总误报预算：", total_budget)
    print("第一阶段使用预算：", used_budget)
    print("第二阶段剩余预算：", remaining_budget)

    return {
        "previous": previous,
        "y": y,
        "amount": amount,
        "dev": dev,
        "check": check,
        "base_alert": base_alert,
        "original_alert": original_alert,
        "base_threshold": base_threshold,
        "original_threshold": original_threshold,
        "remaining_budget": remaining_budget,
        "hard4": hard4
    }


# 5. 训练单个专家

def train_experiment(name, dataset_type, weighted,
                     data, checkpoint, val):

    set_seed(SEED)
    start = time.time()

    print("\n" + "=" * 65)
    print("当前专家模型：", name)

    rows, y_train, weights = load_expert_dataset(
        data, dataset_type, weighted
    )

    model, config = build_model(data, checkpoint)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.BCEWithLogitsLoss(reduction="none")

    # 仅在第一阶段未告警的开发集交易上选择最佳Epoch
    residual_dev = val["dev"] & ~val["base_alert"]

    dev_rows = data["val_rows"][residual_dev]
    y_dev = val["y"][residual_dev]

    best_ap = -np.inf
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        # 冻结编码器，同时关闭其中的Dropout
        model.history_encoder.eval()

        permutation = torch.randperm(len(rows), device=rows.device)
        total_loss = 0.0

        for index in permutation.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)

            logits = forward_batch(model, data, rows[index])

            losses = criterion(logits, y_train[index])

            loss = (losses * weights[index]).mean()

            assert torch.isfinite(loss).item()

            loss.backward()

            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                5.0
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

    # 检查冻结编码器参数是否完全保持不变
    for key, value in model.history_encoder.state_dict().items():
        assert torch.equal(
            value.detach().cpu(),
            checkpoint["encoder_state"][key]
        ), key

    print("冻结编码器权重检查：通过")

    model_path = BASE / f"{name}_model.pt"

    torch.save({
        "model_state": best_state,
        "model_config": config,
        "dataset_type": dataset_type,
        "weighted": weighted,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": float(best_ap)
    }, model_path)

    pd.DataFrame(history).to_csv(
        BASE / f"{name}_history.csv", index=False
    )

    scores = predict(model, data, data["val_rows"])

    # 检查保存后重新加载的预测一致性
    restored = FraudTransformer(**config).to(rows.device)

    saved = torch.load(
        model_path, map_location="cpu", weights_only=True
    )

    restored.load_state_dict(saved["model_state"], strict=True)

    restored_scores = predict(restored, data, data["val_rows"])
    gap = np.max(np.abs(scores - restored_scores))

    assert gap < 1e-5

    summary = {
        "model": name,
        "dataset_type": dataset_type,
        "weighted": weighted,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": best_ap,
        "max_score_gap": gap,
        "seconds": time.time() - start
    }

    print("最佳Epoch：", best_epoch)
    print("最佳剩余样本AP：", best_ap)
    print("重新加载检查：通过")

    return restored_scores, summary


# 6. 计算级联分类指标

def classification_metrics(y, pred, amount):
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())

    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "amount_recall": (
            amount[(y == 1) & pred].sum()
            / amount[y == 1].sum()
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


# 7. 在开发集校准专家阈值

def evaluate_experts(val, scores):
    y = val["y"]
    amount = val["amount"]
    base = val["base_alert"]
    residual_dev = val["dev"] & ~base

    reports = []
    thresholds = []

    for name, score in scores.items():
        # 第二阶段使用剩余的开发集误报预算
        threshold = budget_threshold(
            y[residual_dev],
            score[residual_dev],
            val["remaining_budget"]
        )

        expert_alert = ~base & (score >= threshold)
        cascade_alert = base | expert_alert

        thresholds.append({
            "model": name,
            "base_threshold": val["base_threshold"],
            "expert_threshold": threshold
        })

        for split in ["dev", "check"]:
            mask = val[split]
            residual = mask & ~base

            extra_tp = int((mask & (y == 1) & expert_alert).sum())
            extra_fp = int((mask & (y == 0) & expert_alert).sum())

            residual_fraud = int((residual & (y == 1)).sum())

            hard = residual & val["hard4"]
            hard_count = int(hard.sum())

            result = classification_metrics(
                y[mask], cascade_alert[mask], amount[mask]
            )

            result.update({
                "model": name,
                "split": split,
                "residual_ap": average_precision_score(
                    y[residual], score[residual]
                ),
                "extra_tp": extra_tp,
                "extra_fp": extra_fp,
                "recovery_rate": extra_tp / max(residual_fraud, 1),
                "hard4_count": hard_count,
                "hard4_recovered": int((hard & expert_alert).sum()),
                "hard4_recovery_rate": (
                    (hard & expert_alert).sum() / hard_count
                    if hard_count else np.nan
                )
            })

            if split == "dev":
                assert result["fpr"] <= 0.01 + 1e-12

            reports.append(result)

    # 原SOFT_BEST和预留误报预算后的第一阶段模型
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
        BASE / "hard_expert_freeze_comparison.csv", index=False
    )

    pd.DataFrame(thresholds).to_csv(
        BASE / "hard_expert_freeze_thresholds.csv", index=False
    )

    columns = [
        "model", "recall", "precision", "fpr", "f1",
        "amount_recall", "tp", "fp", "residual_ap",
        "extra_tp", "extra_fp", "hard4_recovered",
        "hard4_recovery_rate"
    ]

    for split in ["dev", "check"]:
        print("\n" + "=" * 100)
        print("评价区间：", split)

        print(
            report.loc[report["split"] == split, columns]
            .round(6).to_string(index=False)
        )

    # 仅根据开发集结果选择专家
    candidates = report[
        (report["split"] == "dev")
        & report["model"].isin(EXPERIMENTS)
    ].sort_values(
        ["recall", "residual_ap", "amount_recall"],
        ascending=False
    )

    selected = candidates.iloc[0]["model"]

    (BASE / "hard_expert_freeze_selected.txt").write_text(
        selected, encoding="utf-8"
    )

    print("\n开发集选出的最佳冻结专家：", selected)

    return report


# 8. 主程序

def main():
    start = time.time()

    assert torch.cuda.is_available(), "CUDA不可用"

    torch.set_num_threads(10)
    device = torch.device("cuda")

    data = load_supervised_data(device)

    checkpoint = torch.load(
        BASE / "GEN_E1_pretrained.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["encoder_config"] == data["model_config"]
    assert data["relations"][0] == "E1"

    val = load_validation(data)

    summaries = []
    scores = {}

    for name, (dataset_type, weighted) in EXPERIMENTS.items():
        score, summary = train_experiment(
            name, dataset_type, weighted,
            data, checkpoint, val
        )

        scores[name] = score
        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            BASE / "hard_expert_freeze_training_summary.csv",
            index=False
        )

        torch.cuda.empty_cache()

    evaluate_experts(val, scores)

    output = val["previous"].copy()

    for name, score in scores.items():
        output[name] = score

    output.to_parquet(
        BASE / "hard_expert_freeze_val_scores.parquet"
    )

    print("\n" + "=" * 75)
    print("困难样本专家冻结训练全部完成")

    print(pd.DataFrame(summaries).round(6).to_string(index=False))

    print("每组监督训练样本：4000")
    print("全部监督训练样本来自原始训练集")
    print("冻结编码器权重未发生变化")
    print("仅使用开发集选择Epoch及分类阈值")
    print("后半段验证集仅用于诊断评价")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部实验结果保存完成")


if __name__ == "__main__":
    main()