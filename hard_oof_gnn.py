import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from hard_oof_tree_models import load_data
from gnn_mlp_baseline import (
    TransactionEncoder, set_seed,
    evaluate, find_thresholds
)

BASE = Path(__file__).resolve().parent
SEED = 42
RELATIONS = [
    "E1", "E4", "E6", "Card2",
    "Address", "P_Email", "R_Email", "Device"
]


# ==========================================
# 1. 定义轻量级异构GNN
# ==========================================

class OOFGraphModel(nn.Module):
    def __init__(self, numeric_dim, cardinalities):
        super().__init__()

        self.encoder = TransactionEncoder(
            numeric_dim=numeric_dim,
            cardinalities=cardinalities,
            embedding_dim=8,
            hidden_dim=128,
            dropout=0.15
        )

        input_dim = 128 * (1 + len(RELATIONS)) + len(RELATIONS)

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x_num, x_cat, neighbors, rows):
        current = self.encoder(x_num[rows], x_cat[rows])

        ids = neighbors[rows]
        b, r, k = ids.shape

        flat_ids = ids.reshape(-1)
        valid = flat_ids >= 0

        # 相同历史节点只编码一次
        embeddings = current.new_zeros((b * r * k, 128))

        if valid.any():
            unique_ids, inverse = torch.unique(
                flat_ids[valid], return_inverse=True
            )
            encoded = self.encoder(
                x_num[unique_ids], x_cat[unique_ids]
            )
            embeddings[valid] = encoded[inverse]

        embeddings = embeddings.reshape(b, r, k, 128)

        # 每一种关系分别聚合
        counts = (ids >= 0).sum(dim=-1)

        history = embeddings.sum(dim=2) / (
            counts.clamp_min(1).unsqueeze(-1)
        )

        count_features = (
            torch.log1p(counts.float()) / math.log1p(k)
        )

        features = torch.cat([
            current,
            history.reshape(b, -1),
            count_features
        ], dim=1)

        return self.classifier(features).squeeze(-1)


# ==========================================
# 2. 每一折独立进行特征预处理
# ==========================================

def preprocess(numeric, categorical, fold, device):
    a = fold["fit_end"]
    c = fold["oof_end"]

    d = len(numeric.columns)
    x_num = np.zeros((c, d * 2), dtype=np.float32)

    numeric_stats = {}

    for j, col in enumerate(numeric.columns):
        values = numeric[col].iloc[:c].to_numpy(
            dtype=np.float32, copy=True
        )
        valid = np.isfinite(values)
        observed = values[:a][valid[:a]]

        mean = float(observed.mean(dtype=np.float64)) if len(observed) else 0.0
        std = float(observed.std(dtype=np.float64)) if len(observed) else 1.0

        if not np.isfinite(std) or std < 1e-8:
            std = 1.0

        x_num[:, j] = np.where(
            valid,
            np.clip((values - mean) / std, -10, 10),
            0
        )

        x_num[:, d + j] = (~valid).astype(np.float32)
        numeric_stats[col] = {"mean": mean, "std": std}

    x_cat = np.zeros(
        (c, len(categorical.columns)), dtype=np.int64
    )

    cardinalities = []
    vocabularies = {}

    for j, col in enumerate(categorical.columns):
        values = categorical[col].iloc[:c]
        counts = values.iloc[:a].value_counts()

        tokens = [
            token for token in counts[counts >= 5].index
            if token != "__MISSING__"
        ]

        vocab = {
            token: i + 2 for i, token in enumerate(tokens)
        }

        # 0：缺失；1：低频或未知类别
        codes = values.map(vocab).fillna(1).to_numpy(
            dtype=np.int64, copy=True
        )

        codes[values.to_numpy() == "__MISSING__"] = 0

        x_cat[:, j] = codes
        cardinalities.append(len(vocab) + 2)
        vocabularies[col] = vocab

    assert np.isfinite(x_num).all()

    config = {
        "numeric_dim": x_num.shape[1],
        "cardinalities": cardinalities
    }

    preprocessing = {
        "numeric_stats": numeric_stats,
        "vocabularies": vocabularies,
        "numeric_columns": list(numeric.columns),
        "categorical_columns": list(categorical.columns)
    }

    print("数值输入维度：", x_num.shape[1])
    print("类别特征数量：", x_cat.shape[1])
    print("各折独立预处理：通过")

    return (
        torch.from_numpy(x_num).to(device),
        torch.from_numpy(x_cat).to(device),
        config,
        preprocessing
    )


# ==========================================
# 3. 建立严格的时序邻居
# ==========================================

def build_neighbors(df, fold, graph_rows, graph_neighbors, device):
    c = fold["oof_end"]
    times = df["TransactionDT"].to_numpy()[:c]

    # 全局图节点编号 -> 当前折内部行号
    mapping = np.full(
        len(graph_neighbors), -1, dtype=np.int64
    )
    mapping[graph_rows[:c]] = np.arange(c)

    k = graph_neighbors.shape[2]

    output = np.full(
        (c, len(RELATIONS), k),
        -1, dtype=np.int64
    )

    for j, relation in enumerate(RELATIONS):
        raw = graph_neighbors[graph_rows[:c], j, :]
        valid = raw >= 0

        mapped = mapping[np.maximum(raw, 0)]

        assert (mapped[valid] >= 0).all(), relation

        safe = np.maximum(mapped, 0)
        gaps = times[:, None] - times[safe]

        # 禁止访问当前及未来交易
        assert (gaps[valid] > 0).all(), relation

        # 粗粒度关系限制在过去24小时内
        if relation not in ["E1", "E4", "E6"]:
            valid = valid & (gaps <= 86400)

        output[:, j, :] = np.where(valid, mapped, -1)

        print(
            relation,
            "邻居覆盖率：",
            round(valid.any(axis=1).mean(), 6)
        )

    print("严格历史邻居时间检查：通过")

    return torch.from_numpy(output).to(device)


# ==========================================
# 4. 模型训练与预测
# ==========================================

@torch.inference_mode()
def predict(model, x_num, x_cat, neighbors, rows, batch_size):
    model.eval()
    scores = []

    for batch in rows.split(batch_size):
        logits = model(x_num, x_cat, neighbors, batch)
        scores.append(torch.sigmoid(logits).cpu().numpy())

    result = np.concatenate(scores).astype(np.float64)

    assert np.isfinite(result).all()
    return result


def run_fold(df, numeric, categorical, fold,
             graph_rows, graph_neighbors, args, device):

    set_seed(SEED)
    start = time.time()

    fold_id = fold["fold"]
    a, b, c = [
        fold[key] for key in
        ["fit_end", "cal_end", "oof_end"]
    ]

    print("\n" + "=" * 65)
    print("正在训练时间折：", fold_id)

    times = df["TransactionDT"].to_numpy()
    assert times[a - 1] < times[a]
    assert times[b - 1] < times[b]

    x_num, x_cat, config, preprocessing = preprocess(
        numeric, categorical, fold, device
    )

    neighbors = build_neighbors(
        df, fold, graph_rows, graph_neighbors, device
    )

    labels = df["isFraud"].to_numpy(dtype=np.int64)
    amount = df["TransactionAmt"].to_numpy(dtype=np.float64)

    y_tensor = torch.tensor(
        labels[:a], dtype=torch.float32, device=device
    )

    model = OOFGraphModel(**config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.001
    )
    criterion = nn.BCEWithLogitsLoss()

    print("模型参数量：", sum(p.numel() for p in model.parameters()))

    # 固定训练轮数，不使用校准集挑选Epoch
    for epoch in range(1, args.epochs + 1):
        model.train()

        permutation = torch.randperm(a, device=device)
        total_loss = 0.0

        for rows in permutation.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)

            logits = model(x_num, x_cat, neighbors, rows)
            loss = criterion(logits, y_tensor[rows])

            assert torch.isfinite(loss).item()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * len(rows)

        print(f"Epoch {epoch:02d} | Loss {total_loss / a:.6f}")

    # ======================================
    # 5. 校准阈值并预测折外交易
    # ======================================

    cal_rows = torch.arange(a, b, device=device)
    oof_rows = torch.arange(b, c, device=device)

    cal_scores = predict(
        model, x_num, x_cat, neighbors,
        cal_rows, args.batch_size
    )

    threshold = find_thresholds(
        labels[a:b], cal_scores
    )["fpr1"]

    oof_scores = predict(
        model, x_num, x_cat, neighbors,
        oof_rows, args.batch_size
    )

    reports = []

    for split, left, right, scores in [
        ("calibration", a, b, cal_scores),
        ("oof", b, c, oof_scores)
    ]:
        result = evaluate(
            labels[left:right],
            scores,
            amount[left:right],
            threshold
        )

        result.update({
            "fold": fold_id,
            "model": "OOF_GNN",
            "split": split,
            "epochs": args.epochs,
            "batch_size": args.batch_size
        })
        reports.append(result)

    assert reports[0]["fpr"] <= 0.01 + 1e-12

    # ======================================
    # 6. 与两个树模型预测结果合并
    # ======================================

    output = pd.read_parquet(
        BASE / f"hard_oof_tree_fold{fold_id}.parquet"
    )

    expected = df.iloc[b:c]

    assert np.array_equal(
        output.index.to_numpy(),
        expected["TransactionID"].to_numpy()
    )

    for col in ["TransactionDT", "TransactionAmt", "isFraud"]:
        assert np.array_equal(
            output[col].to_numpy(),
            expected[col].to_numpy()
        ), col

    assert (output["fold"] == fold_id).all()
    assert output["allowed_for_expert_training"].all()

    output["OOF_GNN"] = oof_scores
    output["threshold_GNN"] = threshold
    output["alert_GNN"] = oof_scores >= threshold

    output["three_model_miss_count"] = (
        (~output["alert_LGB"]).astype(np.int8)
        + (~output["alert_CAT"]).astype(np.int8)
        + (~output["alert_GNN"]).astype(np.int8)
    )

    output["three_model_hard_fraud"] = (
        (output["isFraud"] == 1)
        & (output["three_model_miss_count"] == 3)
    )

    assert (
        output["three_model_hard_fraud"].sum()
        <= output["tree_hard_fraud"].sum()
    )

    # 保存模型、预处理参数以及折外预测结果
    torch.save({
        "model_state": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "model_config": config,
        "preprocessing": preprocessing,
        "relations": RELATIONS,
        "fold": fold,
        "threshold": float(threshold),
        "epochs": args.epochs
    }, BASE / f"OOF_GNN_fold{fold_id}.pt")

    output.to_parquet(
        BASE / f"hard_oof_gnn_fold{fold_id}.parquet"
    )

    pd.DataFrame(reports).to_csv(
        BASE / f"hard_oof_gnn_report_fold{fold_id}.csv",
        index=False
    )

    print(pd.DataFrame(reports).round(6).to_string(index=False))
    print("两个树模型共同漏报：", output["tree_hard_fraud"].sum())
    print("三个模型共同漏报：", output["three_model_hard_fraud"].sum())
    print("当前折耗时：", round(time.time() - start, 2), "秒")
    print("当前折保存完成")


# ==========================================
# 7. 汇总全部折外预测
# ==========================================

def summarize(df, folds):
    paths = [
        BASE / f"hard_oof_gnn_fold{i}.parquet"
        for i in range(1, 4)
    ]

    if not all(p.exists() for p in paths):
        print("部分时间折尚未完成")
        return

    frames = []
    for fold, path in zip(folds, paths):
        frame = pd.read_parquet(path)
        expected = df.iloc[
            fold["oof_start"]:fold["oof_end"]
        ]["TransactionID"].to_numpy()

        assert np.array_equal(frame.index.to_numpy(), expected)
        frames.append(frame)

    output = pd.concat(frames)

    reports = pd.concat([
        pd.read_csv(BASE / f"hard_oof_gnn_report_fold{i}.csv")
        for i in range(1, 4)
    ], ignore_index=True)

    assert reports["epochs"].nunique() == 1
    assert reports["batch_size"].nunique() == 1
    assert output.index.is_unique
    assert len(output) == sum(f["oof_count"] for f in folds)

    fraud = output["isFraud"] == 1
    normal = output["isFraud"] == 0
    count = output["three_model_miss_count"]

    distribution = pd.DataFrame([
        {
            "miss_count": k,
            "fraud_count": int((fraud & (count == k)).sum()),
            "normal_count": int((normal & (count == k)).sum()),
            "fraud_ratio": (fraud & (count == k)).sum() / fraud.sum()
        }
        for k in range(4)
    ])

    output.to_parquet(BASE / "hard_oof_gnn_scores.parquet")
    reports.to_csv(BASE / "hard_oof_gnn_report.csv", index=False)
    distribution.to_csv(
        BASE / "hard_oof_gnn_distribution.csv", index=False
    )

    old = int(output["tree_hard_fraud"].sum())
    new = int(output["three_model_hard_fraud"].sum())

    print("\n" + "=" * 75)
    print("GNN时序折外评价")
    print(reports[[
        "fold", "split", "ap", "precision",
        "recall", "fpr", "amount_recall", "tp", "fp"
    ]].round(6).to_string(index=False))

    print("\n三个模型困难样本分布")
    print(distribution.round(6).to_string(index=False))

    print("\n折外交易数量：", len(output))
    print("折外欺诈数量：", fraud.sum())
    print("两个模型共同漏报：", old)
    print("三个模型共同漏报：", new)
    print("GNN额外识别困难欺诈：", old - new)
    print("折外训练集隔离：通过")
    print("未使用验证集及测试集标签")
    print("尚未训练困难样本专家")
    print("所有结果保存完成")


# ==========================================
# 8. 主程序
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2, 3], default=0)
    args = parser.parse_args()

    assert args.epochs > 0 and args.batch_size > 0
    assert torch.cuda.is_available(), "CUDA不可用"

    device = torch.device("cuda")
    torch.set_num_threads(10)

    df, numeric, categorical, _ = load_data()

    folds = json.loads(
        (BASE / "hard_oof_fold_plan.json").read_text()
    )

    metadata = json.loads(
        (BASE / "gnn_preprocess.json").read_text()
    )
    assert metadata["relations"] == RELATIONS

    node_ids = np.load(BASE / "gnn_node_transaction_ids.npy")
    node_split = np.load(BASE / "gnn_node_split.npy")

    graph_neighbors = np.load(
        BASE / "gnn_neighbors.npy", mmap_mode="r"
    )

    index = pd.Index(node_ids)
    assert index.is_unique

    graph_rows = index.get_indexer(df["TransactionID"])

    assert (graph_rows >= 0).all()
    assert (node_split[graph_rows] == 0).all()

    assert graph_neighbors.shape[0] == len(node_ids)
    assert graph_neighbors.shape[1] == len(RELATIONS)

    for fold in folds:
        if args.fold and args.fold != fold["fold"]:
            continue

        run_fold(
            df, numeric, categorical, fold,
            graph_rows, graph_neighbors, args, device
        )
        torch.cuda.empty_cache()

    summarize(df, folds)


if __name__ == "__main__":
    main()