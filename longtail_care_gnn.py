import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

from gnn_mlp_baseline import (
    TransactionEncoder, set_seed, find_thresholds
)
from transformer_discriminative_baseline import load_supervised_data
from hard_expert_freeze import (
    load_validation, budget_threshold, classification_metrics
)

BASE = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 512
MAX_EPOCHS = 8
PATIENCE = 3
AUX_WEIGHT = 0.5
KEEP_RATIO = 0.5

EXPERIMENTS = {
    "CARE_ALL": "all",
    "CARE_RECENT": "recent",
    "CARE_SIM": "similarity"
}


# 1. 定义时序抗伪装GNN
class TemporalCARE(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        self.mode = mode

        self.encoder = TransactionEncoder(
            numeric_dim=config["numeric_dim"],
            cardinalities=config["cardinalities"],
            embedding_dim=8,
            hidden_dim=128,
            dropout=0.15
        )

        # 标签感知风险评分网络
        self.risk_head = nn.Linear(128, 1)

        # 当前节点128维
        # 八种邻居关系：8 * 128维
        # 八种关系的邻居数量：8维
        self.classifier = nn.Sequential(
            nn.Linear(1160, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1)
        )

    def select_neighbors(self, valid, risk, center_risk):
        if self.mode == "all":
            return valid

        counts = valid.sum(dim=-1)

        # 每种关系保留约50%的有效邻居
        keep_count = torch.ceil(
            counts.float() * KEEP_RATIO
        ).long()

        slots = torch.arange(
            valid.shape[-1], device=valid.device
        ).view(1, 1, -1)

        if self.mode == "recent":
            # 原邻居数组按照最近时间优先排列
            return valid & (slots < keep_count.unsqueeze(-1))

        # 使用预测风险评分计算距离
        distance = (
            risk - center_risk[:, None, None]
        ).abs().detach()

        distance = distance.masked_fill(
            ~valid, float("inf")
        )

        order = distance.argsort(dim=-1)

        chosen = (
            slots < keep_count.unsqueeze(-1)
        ).expand_as(valid)

        keep = torch.zeros_like(valid)

        keep.scatter_(2, order, chosen)

        return keep & valid

    def forward(self, data, rows):
        neighbors = data["neighbors"][rows]
        valid = neighbors >= 0

        # 无效位置使用中心节点临时填充
        # 后续通过mask排除，不参与聚合
        safe = torch.where(
            valid, neighbors, rows[:, None, None]
        )

        # 每个batch只编码一次重复出现的节点
        ids = torch.cat([rows, safe.reshape(-1)])
        unique, inverse = torch.unique(
            ids, return_inverse=True
        )

        encoded = self.encoder(
            data["x_num"][unique],
            data["x_cat"][unique]
        )

        all_embeddings = encoded[inverse]

        current = all_embeddings[:len(rows)]

        neighbor_embeddings = all_embeddings[len(rows):].reshape(
            len(rows), 8, neighbors.shape[-1], 128
        )

        # 辅助风险预测
        current_logits = self.risk_head(
            current
        ).squeeze(-1)

        center_risk = current_logits.sigmoid()

        neighbor_risk = self.risk_head(
            neighbor_embeddings
        ).squeeze(-1).sigmoid()

        keep = self.select_neighbors(
            valid, neighbor_risk, center_risk
        )

        # 对筛选后的邻居进行关系内平均聚合
        weights = keep.unsqueeze(-1).to(
            neighbor_embeddings.dtype
        )

        pooled = (
            neighbor_embeddings * weights
        ).sum(dim=2)

        pooled = pooled / weights.sum(dim=2).clamp_min(1)

        # 三组模型均保留筛选前的邻居数量特征
        counts = torch.log1p(
            valid.sum(dim=-1).float()
        )

        features = torch.cat([
            current,
            pooled.flatten(1),
            counts
        ], dim=1)

        assert features.shape[1] == 1160

        logits = self.classifier(features).squeeze(-1)

        return logits, current_logits


# 2. 加载时序图及节点特征
def load_graph(device):
    data = load_supervised_data(device)

    node_ids = np.load(
        BASE / "gnn_node_transaction_ids.npy"
    )

    assert np.array_equal(
        node_ids, data["node_ids"]
    )

    neighbors = np.load(
        BASE / "gnn_neighbors.npy",
        mmap_mode="r"
    )

    assert neighbors.shape == (472432, 8, 20)

    times = data["times"].cpu().numpy()

    # 分块检查所有图边的时间方向
    for start in range(0, len(times), 4096):
        end = min(start + 4096, len(times))
        block = neighbors[start:end]

        valid = block >= 0
        assert (block >= -1).all()
        assert (block[valid] < len(times)).all()

        safe = np.maximum(block, 0)
        target_times = times[start:end, None, None]

        assert np.all(
            ~valid | (times[safe] < target_times)
        )

        # 检查有效邻居连续排列
        assert not (
            ~valid[..., :-1] & valid[..., 1:]
        ).any()

        # 检查最近的历史邻居排在前面
        adjacent = valid[..., :-1] & valid[..., 1:]
        assert np.all(
            ~adjacent
            | (times[safe[..., :-1]] >= times[safe[..., 1:]])
        )

    data["neighbors"] = torch.tensor(
        np.asarray(neighbors),
        dtype=torch.long,
        device=device
    )

    print("图节点数量：", len(node_ids))
    print("历史邻居形状：", data["neighbors"].shape)
    print("所有图边严格时间隔离：通过")

    # 训练标签仅用于原始训练集节点
    raw = pd.read_parquet(
        BASE / "train_split.parquet",
        columns=["TransactionID", "isFraud"]
    ).set_index("TransactionID")

    train_rows = np.asarray(data["train_rows"])
    ids = node_ids[train_rows]

    assert len(train_rows) == 354324
    assert pd.Index(ids).difference(raw.index).empty

    train_y = raw.loc[ids, "isFraud"].to_numpy()

    assert train_y.sum() == 11988

    labels = np.full(len(node_ids), -1, dtype=np.float32)
    labels[train_rows] = train_y

    data["care_labels"] = torch.as_tensor(
        labels, device=device
    )

    assert (
        data["care_labels"][data["val_rows"]] == -1
    ).all()

    print("训练标签与验证集隔离：通过")

    return data


# 3. 批量预测
@torch.inference_mode()
def predict(model, data, rows):
    model.eval()

    rows = torch.as_tensor(
        rows, dtype=torch.long,
        device=data["x_num"].device
    )

    scores = []

    for batch in rows.split(BATCH_SIZE):
        logits, _ = model(data, batch)

        scores.append(
            logits.sigmoid().cpu().numpy()
        )

    result = np.concatenate(scores).astype(np.float64)

    assert np.isfinite(result).all()

    return result


# 4. 训练单个模型
def train_model(name, mode, data, val):
    start = time.time()
    set_seed(SEED)

    config = data["model_config"]
    device = data["x_num"].device

    model = TemporalCARE(config, mode).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001
    )

    rows = torch.as_tensor(
        data["train_rows"],
        dtype=torch.long,
        device=device
    )

    dev_rows = data["val_rows"][val["dev"]]
    dev_y = val["y"][val["dev"]]

    best_ap = -np.inf
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    history = []

    print("\n" + "=" * 70)
    print("当前模型：", name)
    print("邻居选择模式：", mode)
    print("训练样本数量：", len(rows))
    print("总参数量：", sum(
        p.numel() for p in model.parameters()
    ))

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total_main = 0.0
        total_aux = 0.0

        permutation = torch.randperm(
            len(rows), device=device
        )

        for batch_index in permutation.split(BATCH_SIZE):
            batch = rows[batch_index]
            y = data["care_labels"][batch]

            assert ((y == 0) | (y == 1)).all()

            optimizer.zero_grad(set_to_none=True)

            logits, auxiliary = model(data, batch)

            main_loss = F.binary_cross_entropy_with_logits(
                logits, y
            )

            aux_loss = F.binary_cross_entropy_with_logits(
                auxiliary, y
            )

            loss = main_loss + AUX_WEIGHT * aux_loss

            assert torch.isfinite(loss)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * len(batch)
            total_main += main_loss.item() * len(batch)
            total_aux += aux_loss.item() * len(batch)

        dev_scores = predict(model, data, dev_rows)
        dev_ap = average_precision_score(dev_y, dev_scores)

        record = {
            "epoch": epoch,
            "loss": total_loss / len(rows),
            "main_loss": total_main / len(rows),
            "aux_loss": total_aux / len(rows),
            "dev_ap": dev_ap
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {record['loss']:.6f} | "
            f"Main {record['main_loss']:.6f} | "
            f"Aux {record['aux_loss']:.6f} | "
            f"Dev AP {dev_ap:.6f}"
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
        "mode": mode,
        "keep_ratio": KEEP_RATIO,
        "aux_weight": AUX_WEIGHT,
        "best_epoch": best_epoch,
        "best_dev_ap": float(best_ap)
    }, path)

    restored = TemporalCARE(config, mode).to(device)

    saved = torch.load(
        path, map_location="cpu", weights_only=True
    )

    restored.load_state_dict(
        saved["model_state"], strict=True
    )

    restored_scores = predict(
        restored, data, data["val_rows"]
    )

    gap = float(np.max(np.abs(scores - restored_scores)))
    assert gap < 1e-5

    pd.DataFrame(history).to_csv(
        BASE / f"{name}_history.csv", index=False
    )

    summary = {
        "model": name,
        "mode": mode,
        "best_epoch": best_epoch,
        "best_dev_ap": best_ap,
        "reload_gap": gap,
        "seconds": time.time() - start
    }

    print("最佳Epoch：", best_epoch)
    print("最佳开发集AP：", best_ap)
    print("重新加载检查：通过")

    return restored_scores, summary


# 5. 统一误报预算评价
def evaluate_all(val, scores):
    y = val["y"]
    amount = val["amount"]
    dev = val["dev"]
    base = val["base_alert"]
    original = val["original_alert"]
    residual_dev = dev & ~base

    reports = []
    thresholds = []

    for name, score in scores.items():
        threshold = float(
            find_thresholds(y[dev], score[dev])["fpr1"]
        )

        expert_threshold = budget_threshold(
            y[residual_dev],
            score[residual_dev],
            val["remaining_budget"]
        )

        extra = ~base & (score >= expert_threshold)

        thresholds.append({
            "model": name,
            "standalone_threshold": threshold,
            "base_threshold": val["base_threshold"],
            "expert_threshold": expert_threshold
        })

        for decision, pred in [
            ("standalone", score >= threshold),
            ("cascade", base | extra)
        ]:
            for split in ["dev", "check"]:
                mask = val[split]
                residual = mask & ~base

                result = classification_metrics(
                    y[mask], pred[mask], amount[mask]
                )

                new = mask & pred & ~original
                lost = mask & ~pred & original

                result.update({
                    "model": name,
                    "decision": decision,
                    "split": split,
                    "ap": average_precision_score(
                        y[mask], score[mask]
                    ),
                    "residual_ap": average_precision_score(
                        y[residual], score[residual]
                    ),
                    "new_tp": int((new & (y == 1)).sum()),
                    "lost_tp": int((lost & (y == 1)).sum()),
                    "hard4_detected": int(
                        (mask & val["hard4"] & pred).sum()
                    ),
                    "hard4_new": int(
                        (val["hard4"] & new).sum()
                    )
                })

                if split == "dev":
                    assert result["fpr"] <= 0.01 + 1e-12

                reports.append(result)

    report = pd.DataFrame(reports)
    report["net_tp"] = report["new_tp"] - report["lost_tp"]

    report.to_csv(
        BASE / "longtail_care_comparison.csv", index=False
    )

    pd.DataFrame(thresholds).to_csv(
        BASE / "longtail_care_thresholds.csv", index=False
    )

    columns = [
        "model", "ap", "residual_ap",
        "recall", "precision", "fpr",
        "tp", "fp", "net_tp",
        "hard4_detected", "hard4_new"
    ]

    for decision in ["standalone", "cascade"]:
        for split in ["dev", "check"]:
            mask = (
                (report["decision"] == decision)
                & (report["split"] == split)
            )

            print("\n" + "=" * 100)
            print("决策方式：", decision, "| 评价区间：", split)
            print(
                report.loc[mask, columns]
                .round(6).to_string(index=False)
            )

    return report


# 6. 邻居筛选机制消融
def ablation(report):
    pairs = [
        ("减少邻居数量", "CARE_ALL", "CARE_RECENT"),
        ("风险相似度筛选", "CARE_ALL", "CARE_SIM"),
        ("相似度与时间筛选", "CARE_RECENT", "CARE_SIM")
    ]

    results = []

    for decision in ["standalone", "cascade"]:
        for split in ["dev", "check"]:
            part = report[
                (report["split"] == split)
                & (report["decision"] == decision)
            ].set_index("model")

            for experiment, control, treatment in pairs:
                a, b = part.loc[control], part.loc[treatment]

                results.append({
                    "experiment": experiment,
                    "decision": decision,
                    "split": split,
                    "delta_ap": b["ap"] - a["ap"],
                    "delta_residual_ap": (
                        b["residual_ap"] - a["residual_ap"]
                    ),
                    "delta_tp": b["tp"] - a["tp"],
                    "delta_fp": b["fp"] - a["fp"],
                    "delta_hard4": (
                        b["hard4_detected"] - a["hard4_detected"]
                    )
                })

    result = pd.DataFrame(results)

    result.to_csv(
        BASE / "longtail_care_ablation.csv", index=False
    )

    print("\n邻居筛选机制消融实验：")
    print(result.round(6).to_string(index=False))


# 7. 主程序
def main():
    start = time.time()
    assert torch.cuda.is_available()

    torch.set_num_threads(10)
    device = torch.device("cuda")

    data = load_graph(device)
    val = load_validation(data)

    scores = {}
    summaries = []

    for name, mode in EXPERIMENTS.items():
        score, summary = train_model(
            name, mode, data, val
        )

        scores[name] = score
        summaries.append(summary)
        torch.cuda.empty_cache()

    # 读取之前的实验结果
    previous = pd.read_parquet(
        BASE / "longtail_deep_val_scores.parquet"
    )

    ids = val["previous"].index

    assert previous.index.is_unique
    assert len(previous) == len(ids)
    assert previous.index.difference(ids).empty

    previous = previous.loc[ids].copy()

    for col in ["isFraud", "TransactionDT", "TransactionAmt"]:
        assert np.array_equal(
            previous[col], val["previous"][col]
        )

    # 历史模型对照
    for name in [
        "SOFT_BEST", "HET_MEAN",
        "HET_T3_WINDOW", "HET_T5_WEIGHT",
        "GEN_FT", "DEEP_RAW"
    ]:
        scores[name] = previous[name].to_numpy(
            dtype=np.float64
        )

    report = evaluate_all(val, scores)
    ablation(report)

    # 只在开发集选择新的GNN
    candidates = report[
        (report["split"] == "dev")
        & (report["decision"] == "standalone")
        & report["model"].isin(EXPERIMENTS)
    ].sort_values(
        ["tp", "fp", "ap"],
        ascending=[False, True, False]
    )

    best = candidates.iloc[0]["model"]

    print("\n开发集最佳CARE变体：", best)

    (BASE / "longtail_care_selected.txt").write_text(
        best, encoding="utf-8"
    )

    for name in EXPERIMENTS:
        previous[name] = scores[name]

    previous.to_parquet(
        BASE / "longtail_care_val_scores.parquet"
    )

    summary = pd.DataFrame(summaries)
    summary.to_csv(
        BASE / "longtail_care_training_summary.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("时序抗伪装GNN实验完成")
    print(summary.round(6).to_string(index=False))

    print("原始训练集监督训练：354324笔")
    print("邻居筛选未使用真实欺诈标签")
    print("所有历史邻居严格早于当前交易")
    print("仅开发集用于Epoch及阈值选择")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()