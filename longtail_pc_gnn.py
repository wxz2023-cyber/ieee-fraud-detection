import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

from longtail_care_gnn import TemporalCARE, load_graph, predict
from gnn_mlp_baseline import set_seed, find_thresholds
from hard_expert_freeze import (
    load_validation, budget_threshold, classification_metrics
)

BASE = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 512
MAX_EPOCHS = 8
PATIENCE = 3
POS_RATIO = 0.25
AUX_WEIGHT = 0.5

EXPERIMENTS = {
    "PC_PICK": "all",
    "PC_RECENT": "recent",
    "PC_SIM": "similarity",
    "PC_CHOOSE": "adaptive"
}


# 1. 动态邻居筛选模型
class TemporalPC(TemporalCARE):
    def select_neighbors(self, valid, risk, center_risk):
        if self.mode != "adaptive":
            return super().select_neighbors(
                valid, risk, center_risk
            )

        counts = valid.sum(dim=-1)

        # 风险越高，保留的邻居比例越大
        ratio = 0.5 + 0.5 * center_risk.detach()

        keep_count = torch.ceil(
            counts.float() * ratio[:, None]
        ).long()

        distance = (
            risk - center_risk[:, None, None]
        ).abs().detach()

        distance = distance.masked_fill(~valid, torch.inf)
        order = distance.argsort(dim=-1)

        slots = torch.arange(
            valid.shape[-1], device=valid.device
        ).view(1, 1, -1)

        chosen = (
            slots < keep_count.unsqueeze(-1)
        ).expand_as(valid)

        keep = torch.zeros_like(valid)
        keep.scatter_(2, order, chosen)

        return keep & valid


# 2. Pick：类别均衡中心节点抽样
def balanced_sample(data, epoch):
    device = data["x_num"].device

    rows = torch.as_tensor(
        data["train_rows"], device=device, dtype=torch.long
    )

    labels = data["care_labels"][rows]

    positive = rows[labels == 1]
    negative = rows[labels == 0]

    assert len(positive) == 11988
    assert len(negative) == 342336

    # 保持每轮中心节点实例总数不变
    n_positive = round(len(rows) * POS_RATIO)
    n_negative = len(rows) - n_positive

    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + epoch)

    # 每个真实欺诈至少参与一次训练
    repeats, remainder = divmod(n_positive, len(positive))

    pos_order = torch.randperm(
        len(positive), generator=generator, device=device
    )

    sampled_positive = torch.cat([
        positive.repeat(repeats),
        positive[pos_order[:remainder]]
    ])

    # 正常节点无放回抽样
    neg_order = torch.randperm(
        len(negative), generator=generator, device=device
    )

    sampled_negative = negative[neg_order[:n_negative]]

    sampled = torch.cat([
        sampled_positive, sampled_negative
    ])

    order = torch.randperm(
        len(sampled), generator=generator, device=device
    )

    sampled = sampled[order]

    assert len(sampled) == len(rows)
    assert data["care_labels"][sampled].sum().item() == n_positive
    assert torch.unique(sampled_positive).numel() == len(positive)

    return sampled


# 3. 检查抽样与邻居选择机制
def check_sampling(data):
    sampled = balanced_sample(data, 1)

    y = data["care_labels"][sampled]

    print("\n类别均衡抽样检查：")
    print("每轮节点实例：", len(sampled))
    print("欺诈节点实例：", int(y.sum().item()))
    print("正常节点实例：", int((y == 0).sum().item()))
    print("不同欺诈节点：", torch.unique(sampled[y == 1]).numel())
    print("不同正常节点：", torch.unique(sampled[y == 0]).numel())
    print("欺诈抽样比例：", y.mean().item())
    print("抽样检查：通过")

    # 不允许选中填充邻居
    model = TemporalPC(data["model_config"], "adaptive")
    valid = torch.tensor([[[True, True, False, False]]])
    risk = torch.tensor([[[0.2, 0.9, 0.0, 0.0]]])
    center = torch.tensor([0.8])

    keep = model.select_neighbors(valid, risk, center)

    assert not (keep & ~valid).any()
    assert keep.sum().item() == 2

    print("邻居选择检查：通过")


# 4. 训练模型
def train_model(name, mode, data, val):
    start = time.time()
    set_seed(SEED)

    device = data["x_num"].device
    config = data["model_config"]

    model = TemporalPC(config, mode).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.001
    )

    dev_rows = data["val_rows"][val["dev"]]
    dev_y = val["y"][val["dev"]]

    best_ap = -np.inf
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    history = []

    print("\n" + "=" * 65)
    print("当前模型：", name)
    print("邻居选择：", mode)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        rows = balanced_sample(data, epoch)
        total_loss = 0.0
        total_main = 0.0
        total_aux = 0.0

        for batch in rows.split(BATCH_SIZE):
            y = data["care_labels"][batch]

            optimizer.zero_grad(set_to_none=True)

            logits, auxiliary = model(data, batch)

            main_loss = F.binary_cross_entropy_with_logits(logits, y)
            aux_loss = F.binary_cross_entropy_with_logits(auxiliary, y)

            loss = main_loss + AUX_WEIGHT * aux_loss

            assert torch.isfinite(loss).item()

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
        "positive_sampling_ratio": POS_RATIO,
        "aux_weight": AUX_WEIGHT,
        "best_epoch": best_epoch,
        "best_dev_ap": float(best_ap)
    }, path)

    restored = TemporalPC(config, mode).to(device)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored.load_state_dict(saved["model_state"], strict=True)

    restored_scores = predict(restored, data, data["val_rows"])

    gap = float(np.max(np.abs(scores - restored_scores)))
    assert gap < 1e-5

    pd.DataFrame(history).to_csv(
        BASE / f"{name}_history.csv", index=False
    )

    summary = {
        "model": name,
        "mode": mode,
        "best_epoch": best_epoch,
        "trained_epochs": len(history),
        "best_dev_ap": best_ap,
        "reload_gap": gap,
        "seconds": time.time() - start
    }

    print("最佳Epoch：", best_epoch)
    print("最佳开发集AP：", best_ap)
    print("重新加载检查：通过")

    return restored_scores, summary


# 5. 独立分类与级联评价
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
                    "within_fpr_limit": result["fpr"] <= 0.01
                })

                if split == "dev":
                    assert result["fpr"] <= 0.01 + 1e-12

                reports.append(result)

    report = pd.DataFrame(reports)
    report["net_tp"] = report["new_tp"] - report["lost_tp"]

    report.to_csv(
        BASE / "longtail_pc_comparison.csv", index=False
    )
    pd.DataFrame(thresholds).to_csv(
        BASE / "longtail_pc_thresholds.csv", index=False
    )

    columns = [
        "model", "ap", "residual_ap", "recall", "precision",
        "fpr", "tp", "fp", "net_tp", "hard4_detected"
    ]

    for decision in ["standalone", "cascade"]:
        for split in ["dev", "check"]:
            mask = (
                (report["decision"] == decision)
                & (report["split"] == split)
            )

            print("\n决策方式：", decision, "| 评价区间：", split)
            print(
                report.loc[mask, columns]
                .round(6).to_string(index=False)
            )

    return report


# 6. 类别抽样与邻居选择消融
def ablation(report):
    pairs = [
        ("均衡抽样_ALL", "CARE_ALL", "PC_PICK"),
        ("均衡抽样_RECENT", "CARE_RECENT", "PC_RECENT"),
        ("均衡抽样_SIM", "CARE_SIM", "PC_SIM"),
        ("近期邻居筛选", "PC_PICK", "PC_RECENT"),
        ("相似度邻居筛选", "PC_RECENT", "PC_SIM"),
        ("动态保留机制", "PC_SIM", "PC_CHOOSE")
    ]

    results = []

    for decision in ["standalone", "cascade"]:
        for split in ["dev", "check"]:
            part = report[
                (report["decision"] == decision)
                & (report["split"] == split)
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
    result.to_csv(BASE / "longtail_pc_ablation.csv", index=False)

    print("\nPC-GNN消融实验：")
    print(result.round(6).to_string(index=False))


# 7. 主程序
def main():
    start = time.time()

    assert torch.cuda.is_available()
    torch.set_num_threads(10)

    data = load_graph(torch.device("cuda"))
    val = load_validation(data)

    check_sampling(data)

    previous = pd.read_parquet(
        BASE / "longtail_care_val_scores.parquet"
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

    scores = {}
    summaries = []

    for name, mode in EXPERIMENTS.items():
        score, summary = train_model(name, mode, data, val)

        scores[name] = score
        previous[name] = score
        summaries.append(summary)

        torch.cuda.empty_cache()

    # 复用历史模型
    for name in [
        "CARE_ALL", "CARE_RECENT", "CARE_SIM",
        "SOFT_BEST", "LGB", "CAT_D",
        "HET_MEAN", "HET_T3_WINDOW", "GEN_FT", "DEEP_RAW"
    ]:
        scores[name] = previous[name].to_numpy(dtype=np.float64)

    report = evaluate_all(val, scores)
    ablation(report)

    candidates = report[
        (report["decision"] == "standalone")
        & (report["split"] == "dev")
        & report["model"].isin(EXPERIMENTS)
    ].sort_values(
        ["tp", "fp", "ap"], ascending=[False, True, False]
    )

    best = candidates.iloc[0]

    print("\n开发集最佳PC变体：", best["model"])

    (BASE / "longtail_pc_selected.txt").write_text(
        best["model"], encoding="utf-8"
    )

    previous.to_parquet(
        BASE / "longtail_pc_val_scores.parquet"
    )

    summary = pd.DataFrame(summaries)
    summary.to_csv(
        BASE / "longtail_pc_training_summary.csv", index=False
    )

    print("\n" + "=" * 70)
    print("PC-GNN时序变体实验完成")
    print(summary.round(6).to_string(index=False))
    print("每轮中心节点实例：354324")
    print("训练节点欺诈抽样比例：25%")
    print("未生成新的欺诈交易")
    print("推理邻居筛选不使用真实标签")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()