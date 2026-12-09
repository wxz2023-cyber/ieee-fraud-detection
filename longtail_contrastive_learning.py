import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

from transformer_discriminative_baseline import (
    FraudTransformer, load_supervised_data
)
from gnn_mlp_baseline import set_seed
from hard_expert_freeze import (
    load_expert_dataset, load_validation,
    forward_batch, predict, budget_threshold,
    classification_metrics
)
from longtail_focal_training import build_rare_mask

BASE = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 20
PATIENCE = 3
TEMPERATURE = 0.1
LAMBDA = 0.1

EXPERIMENTS = {
    "CL_BCE_CONTROL": "bce",
    "CL_SUPCON": "supcon",
    "CL_MODE_SUPCON": "mode"
}


# 1. 监督对比损失
def contrastive_loss(z, labels, clusters, mode):
    z = F.normalize(z, dim=1)

    similarity = z @ z.T / TEMPERATURE

    n = len(z)
    not_self = ~torch.eye(
        n, dtype=torch.bool, device=z.device
    )

    same_label = labels[:, None] == labels[None, :]

    positive = same_label & not_self
    allowed = not_self.clone()

    if mode == "mode":
        both_fraud = (
            (labels[:, None] == 1)
            & (labels[None, :] == 1)
        )

        different_cluster = (
            clusters[:, None] != clusters[None, :]
        )

        ignored = both_fraud & different_cluster

        # 不同欺诈簇既不拉近，也不推远
        positive = positive & ~ignored
        allowed = allowed & ~ignored

    positive_count = positive.sum(dim=1)
    valid = positive_count > 0

    if not valid.any():
        return z.sum() * 0.0

    masked = similarity.masked_fill(~allowed, -torch.inf)

    denominator = torch.logsumexp(
        masked[valid], dim=1, keepdim=True
    )

    log_prob = similarity[valid] - denominator

    log_prob = log_prob.masked_fill(
        ~positive[valid], 0.0
    )

    loss = -(
        log_prob.sum(dim=1)
        / positive_count[valid]
    ).mean()

    return loss


# 2. 损失函数检查
def check_loss():
    z = torch.tensor([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.0, 1.0],
        [0.1, 0.9]
    ], requires_grad=True)

    labels = torch.tensor([1, 1, 0, 0])
    clusters = torch.tensor([2, 2, -1, -1])

    for mode in ["supcon", "mode"]:
        loss = contrastive_loss(
            z, labels, clusters, mode
        )

        assert torch.isfinite(loss)
        assert loss.item() >= 0

        loss.backward()

        assert torch.isfinite(z.grad).all()
        z.grad = None

    print("对比损失与梯度检查：通过")


# 3. 加载训练样本的聚类标签
def load_clusters(data, rows, labels):
    fraud = pd.read_parquet(
        BASE / "longtail_fraud_clusters.parquet"
    )

    ids = data["node_ids"][rows.cpu().numpy()]

    clusters = fraud["cluster"].reindex(ids)
    positive = labels.cpu().numpy() == 1

    assert clusters[positive].notna().all()

    values = clusters.fillna(-1).to_numpy(
        dtype=np.int64
    )

    assert (values[positive] >= 0).all()
    assert (values[~positive] == -1).all()

    return torch.as_tensor(values, device=rows.device)


# 4. 构建模型
def build_model(data, checkpoint):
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

    return model, config


# 5. 训练单个模型
def train_model(name, mode, data, checkpoint, val):
    start = time.time()
    set_seed(SEED)

    rows, labels, _ = load_expert_dataset(
        data, "cluster", False
    )

    clusters = load_clusters(data, rows, labels)
    model, config = build_model(data, checkpoint)

    projector = nn.Sequential(
        nn.Linear(128, 128),
        nn.GELU(),
        nn.Linear(128, 64)
    ).to(rows.device)

    # 获取原有Fusion网络的128维输出
    captured = {}

    def capture_features(module, inputs, output):
        captured["features"] = output

    hook = model.fusion.register_forward_hook(
        capture_features
    )

    optimizer = torch.optim.AdamW([
        {
            "params": model.history_encoder.parameters(),
            "lr": 0.0001
        },
        {
            "params": (
                list(model.fusion.parameters())
                + list(model.classifier.parameters())
                + list(projector.parameters())
            ),
            "lr": 0.0005
        }
    ], weight_decay=0.001)

    criterion = nn.BCEWithLogitsLoss()

    residual_dev = val["dev"] & ~val["base_alert"]
    dev_rows = data["val_rows"][residual_dev]
    dev_y = val["y"][residual_dev]

    best_ap = -np.inf
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    history = []

    # 三组模型使用一致的随机种子
    set_seed(SEED)

    print("\n" + "=" * 65)
    print("当前模型：", name)
    print("训练方式：", mode)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        projector.train()

        total_bce = 0.0
        total_con = 0.0
        total_loss = 0.0

        permutation = torch.randperm(
            len(rows), device=rows.device
        )

        for index in permutation.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)

            logits = forward_batch(
                model, data, rows[index]
            )

            features = captured.pop("features")
            assert features.shape == (len(index), 128)

            bce = criterion(logits, labels[index])

            if mode == "bce":
                con = bce.new_zeros(())
            else:
                z = projector(features)

                con = contrastive_loss(
                    z, labels[index],
                    clusters[index], mode
                )

            loss = bce + LAMBDA * con

            assert torch.isfinite(loss)

            loss.backward()

            nn.utils.clip_grad_norm_(
                list(model.parameters())
                + list(projector.parameters()), 5.0
            )

            optimizer.step()

            total_bce += bce.item() * len(index)
            total_con += con.item() * len(index)
            total_loss += loss.item() * len(index)

        dev_scores = predict(model, data, dev_rows)
        captured.clear()

        dev_ap = average_precision_score(
            dev_y, dev_scores
        )

        record = {
            "epoch": epoch,
            "bce_loss": total_bce / len(rows),
            "contrastive_loss": total_con / len(rows),
            "total_loss": total_loss / len(rows),
            "dev_residual_ap": dev_ap
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d} | "
            f"BCE {record['bce_loss']:.6f} | "
            f"SupCon {record['contrastive_loss']:.6f} | "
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

    hook.remove()
    model.load_state_dict(best_state)

    scores = predict(model, data, data["val_rows"])

    # 推理阶段只保存欺诈分类模型
    path = BASE / f"{name}_model.pt"

    torch.save({
        "model_state": best_state,
        "model_config": config,
        "mode": mode,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": float(best_ap)
    }, path)

    restored = FraudTransformer(**config).to(rows.device)

    saved = torch.load(
        path, map_location="cpu", weights_only=True
    )

    restored.load_state_dict(
        saved["model_state"], strict=True
    )

    restored_scores = predict(
        restored, data, data["val_rows"]
    )

    gap = np.max(np.abs(scores - restored_scores))
    assert gap < 1e-5

    pd.DataFrame(history).to_csv(
        BASE / f"{name}_history.csv", index=False
    )

    summary = {
        "model": name,
        "mode": mode,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": best_ap,
        "reload_gap": gap,
        "seconds": time.time() - start
    }

    return restored_scores, summary


# 6. 在统一误报预算下评价
def evaluate_all(val, scores, rare_mask):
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
            rare = mask & rare_mask

            result = classification_metrics(
                y[mask], final[mask], amount[mask]
            )

            result.update({
                "model": name,
                "split": split,
                "residual_ap": average_precision_score(
                    y[residual], score[residual]
                ),
                "extra_tp": int(
                    (mask & (y == 1) & extra).sum()
                ),
                "extra_fp": int(
                    (mask & (y == 0) & extra).sum()
                ),
                "hard4_recovered": int(
                    (mask & val["hard4"] & extra).sum()
                ),
                "rare_count": int(rare.sum()),
                "rare_recovered": int((rare & extra).sum()),
                "rare_recall": (
                    (rare & final).sum() / max(rare.sum(), 1)
                )
            })

            if split == "dev":
                assert result["fpr"] <= 0.01 + 1e-12

            reports.append(result)

    for split in ["dev", "check"]:
        mask = val[split]
        rare = mask & rare_mask
        pred = val["original_alert"]

        result = classification_metrics(
            y[mask], pred[mask], amount[mask]
        )

        result.update({
            "model": "SOFT_BEST_ORIGINAL",
            "split": split,
            "rare_count": int(rare.sum()),
            "rare_recall": (
                (rare & pred).sum() / max(rare.sum(), 1)
            )
        })

        reports.append(result)

    report = pd.DataFrame(reports)

    report.to_csv(
        BASE / "longtail_contrastive_comparison.csv",
        index=False
    )

    pd.DataFrame(thresholds).to_csv(
        BASE / "longtail_contrastive_thresholds.csv",
        index=False
    )

    columns = [
        "model", "recall", "precision", "fpr",
        "tp", "fp", "residual_ap",
        "extra_tp", "extra_fp",
        "hard4_recovered", "rare_recall"
    ]

    for split in ["dev", "check"]:
        print("\n评价区间：", split)
        print(
            report.loc[report["split"] == split, columns]
            .round(6).to_string(index=False)
        )

    candidates = report[
        (report["split"] == "dev")
        & report["model"].isin(EXPERIMENTS)
    ].sort_values(
        ["recall", "residual_ap"],
        ascending=False
    )

    print("\n开发集最佳新专家：",
          candidates.iloc[0]["model"])

    return report


# 7. 消融实验
def ablation(report):
    results = []

    pairs = [
        ("普通对比学习", "CL_BCE_CONTROL", "CL_SUPCON"),
        ("模式感知对比学习", "CL_BCE_CONTROL", "CL_MODE_SUPCON"),
        ("模式感知机制", "CL_SUPCON", "CL_MODE_SUPCON")
    ]

    for split in ["dev", "check"]:
        part = report[
            report["split"] == split
        ].set_index("model")

        for name, control, treatment in pairs:
            a, b = part.loc[control], part.loc[treatment]

            results.append({
                "experiment": name,
                "split": split,
                "delta_residual_ap": (
                    b["residual_ap"] - a["residual_ap"]
                ),
                "delta_tp": b["tp"] - a["tp"],
                "delta_fp": b["fp"] - a["fp"],
                "delta_hard4": (
                    b["hard4_recovered"] - a["hard4_recovered"]
                ),
                "delta_rare_recall": (
                    b["rare_recall"] - a["rare_recall"]
                )
            })

    result = pd.DataFrame(results)

    result.to_csv(
        BASE / "longtail_contrastive_ablation.csv",
        index=False
    )

    print("\n对比学习消融实验：")
    print(result.round(6).to_string(index=False))


# 8. 主程序
def main():
    start = time.time()

    assert torch.cuda.is_available()
    torch.set_num_threads(10)

    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    check_loss()

    device = torch.device("cuda")
    data = load_supervised_data(device)

    checkpoint = torch.load(
        BASE / "GEN_E1_pretrained.pt",
        map_location="cpu", weights_only=True
    )

    assert checkpoint["encoder_config"] == data["model_config"]

    val = load_validation(data)

    previous = pd.read_parquet(
        BASE / "longtail_focal_val_scores.parquet"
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
    summaries = []

    for name, mode in EXPERIMENTS.items():
        score, summary = train_model(
            name, mode, data, checkpoint, val
        )

        scores[name] = score
        previous[name] = score
        summaries.append(summary)

        torch.cuda.empty_cache()

    # 保留上一阶段的主要对照模型
    for name in [
        "HARD_BCE",
        "CLUSTER_BCE",
        "HARD_FOCAL",
        "CLUSTER_FOCAL",
        "SOFT_RESCAN",
        "GNN_RESCAN",
        "GEN_FT_RESCAN"
    ]:
        scores[name] = previous[name].to_numpy(
            dtype=np.float64
        )

    rare_mask = build_rare_mask(data, checkpoint, val)

    report = evaluate_all(val, scores, rare_mask)
    ablation(report)

    previous.to_parquet(
        BASE / "longtail_contrastive_val_scores.parquet"
    )

    pd.DataFrame(summaries).to_csv(
        BASE / "longtail_contrastive_training_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("监督对比学习实验完成")
    print(pd.DataFrame(summaries).round(6).to_string(index=False))

    print("每组监督训练样本：4000")
    print("欺诈训练样本：1000")
    print("正常训练样本：3000")
    print("未使用验证集进行梯度训练")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()