import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import normalize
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

EXPERIMENTS = {
    "HARD_BCE": ("hard", 0.0),
    "CLUSTER_BCE": ("cluster", 0.0),
    "HARD_FOCAL": ("hard", 2.0),
    "CLUSTER_FOCAL": ("cluster", 2.0)
}


# 1. 定义焦点损失
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)

        if self.gamma == 0:
            return bce.mean()

        # 数值稳定地计算 1 - p_t
        difficulty = -torch.expm1(-bce)

        return (difficulty.pow(self.gamma) * bce).mean()


def check_loss():
    logits = torch.tensor([4.0, 0.0, -4.0])
    targets = torch.tensor([1.0, 1.0, 1.0])

    bce = nn.BCEWithLogitsLoss()(logits, targets)
    focal0 = FocalLoss(0)(logits, targets)

    assert torch.allclose(bce, focal0)
    print("Focal Loss退化为BCE检查：通过")


# 2. 构建专家模型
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


# 3. 使用固定聚类模型标记验证集低频欺诈
@torch.inference_mode()
def build_rare_mask(data, checkpoint, val):
    cluster_model = joblib.load(
        BASE / "longtail_cluster_model.joblib"
    )

    train_clusters = pd.read_parquet(
        BASE / "longtail_fraud_clusters.parquet"
    )

    rare_clusters = (
        train_clusters.groupby("cluster").size()
        .nsmallest(4).index.to_numpy()
    )

    model, _ = build_model(data, checkpoint)
    encoder = model.history_encoder
    encoder.eval()

    positive = val["y"] == 1
    rows = data["val_rows"][positive]

    rows = torch.as_tensor(
        rows, device=data["x_num"].device,
        dtype=torch.long
    )

    parts = []

    for batch in rows.split(512):
        current = encoder.input_encoder.transaction_encoder(
            data["x_num"][batch],
            data["x_cat"][batch]
        )

        history = encoder(
            data["x_num"],
            data["x_cat"],
            data["times"],
            data["history_ids"][batch, 0, :]
        )

        parts.append(
            torch.cat([current, history], dim=1)
            .cpu().numpy()
        )

    z = np.concatenate(parts)

    z = np.concatenate([
        normalize(z[:, :128]),
        normalize(z[:, 128:])
    ], axis=1) / np.sqrt(2)

    z = z.astype(np.float32)

    z = cluster_model["pca"].transform(z)
    clusters = cluster_model["kmeans"].predict(z)

    rare_mask = np.zeros(len(val["y"]), dtype=bool)
    rare_mask[positive] = np.isin(clusters, rare_clusters)

    print("训练集确定的低频欺诈簇：", rare_clusters)
    print("低频欺诈分群诊断完成")

    return rare_mask


# 4. 训练单个专家
def train_expert(name, dataset_type, gamma, data, checkpoint, val):
    set_seed(SEED)
    start = time.time()

    print("\n" + "=" * 65)
    print("当前模型：", name)
    print("Focal Gamma：", gamma)

    rows, y_train, _ = load_expert_dataset(
        data, dataset_type, False
    )

    model, config = build_model(data, checkpoint)

    optimizer = torch.optim.AdamW([
        {
            "params": model.history_encoder.parameters(),
            "lr": 0.0001
        },
        {
            "params": (
                list(model.fusion.parameters())
                + list(model.classifier.parameters())
            ),
            "lr": 0.0005
        }
    ], weight_decay=0.001)

    criterion = FocalLoss(gamma)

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
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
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

    scores = predict(model, data, data["val_rows"])

    path = BASE / f"{name}_model.pt"

    torch.save({
        "model_state": best_state,
        "model_config": config,
        "dataset_type": dataset_type,
        "gamma": gamma,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": float(best_ap)
    }, path)

    # 检查模型保存与重新加载
    restored = FraudTransformer(**config).to(rows.device)
    saved = torch.load(
        path, map_location="cpu", weights_only=True
    )
    restored.load_state_dict(saved["model_state"], strict=True)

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
        "dataset_type": dataset_type,
        "gamma": gamma,
        "best_epoch": best_epoch,
        "best_dev_residual_ap": best_ap,
        "reload_gap": gap,
        "seconds": time.time() - start
    }

    print("最佳Epoch：", best_epoch)
    print("最佳Residual AP：", best_ap)
    print("重新加载检查：通过")

    return restored_scores, summary


# 5. 在统一误报预算下评价模型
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
            hard = residual & val["hard4"]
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
                "hard4_recovered": int((hard & extra).sum()),
                "rare_count": int(rare.sum()),
                "rare_recovered": int((rare & extra).sum()),
                "rare_recall": (
                    (rare & final).sum() / max(rare.sum(), 1)
                )
            })

            if split == "dev":
                assert result["fpr"] <= 0.01 + 1e-12

            reports.append(result)

    # 原传统集成模型
    for split in ["dev", "check"]:
        mask = val[split]
        pred = val["original_alert"]
        rare = mask & rare_mask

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
        BASE / "longtail_focal_comparison.csv", index=False
    )

    pd.DataFrame(thresholds).to_csv(
        BASE / "longtail_focal_thresholds.csv", index=False
    )

    columns = [
        "model", "recall", "precision", "fpr",
        "f1", "tp", "fp", "residual_ap",
        "extra_tp", "extra_fp",
        "hard4_recovered", "rare_count",
        "rare_recovered", "rare_recall"
    ]

    for split in ["dev", "check"]:
        print("\n" + "=" * 100)
        print("评价区间：", split)
        print(
            report.loc[report["split"] == split, columns]
            .round(6).to_string(index=False)
        )

    candidates = report[
        (report["split"] == "dev")
        & report["model"].isin(EXPERIMENTS)
    ]

    selected = candidates.sort_values(
        ["recall", "residual_ap"],
        ascending=False
    ).iloc[0]["model"]

    print("\n开发集最佳新专家：", selected)

    return report


# 6. 抽样与损失函数消融分析
def ablation(report):
    pairs = [
        ("均衡抽样_BCE", "HARD_BCE", "CLUSTER_BCE"),
        ("均衡抽样_FOCAL", "HARD_FOCAL", "CLUSTER_FOCAL"),
        ("焦点损失_HARD", "HARD_BCE", "HARD_FOCAL"),
        ("焦点损失_CLUSTER", "CLUSTER_BCE", "CLUSTER_FOCAL")
    ]

    results = []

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
        BASE / "longtail_focal_ablation.csv", index=False
    )

    print("\n抽样与损失函数消融实验：")
    print(result.round(6).to_string(index=False))


# 7. 主程序
def main():
    start = time.time()
    assert torch.cuda.is_available(), "CUDA不可用"

    torch.set_num_threads(10)

    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    device = torch.device("cuda")
    check_loss()

    data = load_supervised_data(device)

    checkpoint = torch.load(
        BASE / "GEN_E1_pretrained.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["encoder_config"] == data["model_config"]

    val = load_validation(data)

    scores = {}
    summaries = []

    for name, (dataset_type, gamma) in EXPERIMENTS.items():
        score, summary = train_expert(
            name, dataset_type, gamma,
            data, checkpoint, val
        )

        scores[name] = score
        summaries.append(summary)
        torch.cuda.empty_cache()

    # 使用已有基础模型进行二次筛选的对照
    for name, source in [
        ("SOFT_RESCAN", "SOFT_BEST"),
        ("GNN_RESCAN", "HET_T3_WINDOW"),
        ("GEN_FT_RESCAN", "GEN_FT")
    ]:
        scores[name] = val["previous"][source].to_numpy(
            dtype=np.float64
        )

    # 所有模型训练结束后，才进行低频群体诊断
    rare_mask = build_rare_mask(data, checkpoint, val)

    report = evaluate_all(val, scores, rare_mask)
    ablation(report)

    output = val["previous"].copy()

    for name, score in scores.items():
        output[name] = score

    output.to_parquet(
        BASE / "longtail_focal_val_scores.parquet"
    )

    pd.DataFrame(summaries).to_csv(
        BASE / "longtail_focal_training_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("聚类均衡抽样与Focal Loss实验完成")
    print(pd.DataFrame(summaries).round(6).to_string(index=False))
    print("每组专项监督训练样本：4000")
    print("所有训练样本来自原始训练集")
    print("仅开发集用于Epoch与分类阈值选择")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()