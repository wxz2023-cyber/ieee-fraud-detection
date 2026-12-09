import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from hard_oof_tree_models import load_data
from hard_oof_gnn import preprocess
from transformer_discriminative_baseline import FraudTransformer
from gnn_mlp_baseline import set_seed, evaluate, find_thresholds

BASE = Path(__file__).resolve().parent
SEED = 42


# ==========================================
# 1. 构建每一折的严格历史序列
# ==========================================

def build_history(df, fold, node_ids, histories, graph_rows, device):
    c = fold["oof_end"]
    times = df["TransactionDT"].to_numpy()[:c]

    mapping = np.full(len(node_ids), -1, dtype=np.int64)
    mapping[graph_rows[:c]] = np.arange(c)

    # 仅使用E1历史关系
    raw = histories[graph_rows[:c], 0, :]
    valid = raw >= 0

    mapped = mapping[np.maximum(raw, 0)]

    assert (mapped[valid] >= 0).all()

    history = np.where(valid, mapped, -1)

    safe = np.maximum(history, 0)
    gaps = times[:, None] - times[safe]

    # 不允许当前交易进入自身历史
    assert (gaps[valid] > 0).all()

    # 验证历史序列有效节点位于前部
    lengths = valid.sum(axis=1)
    expected = np.arange(history.shape[1])[None, :] < lengths[:, None]

    assert np.array_equal(valid, expected)

    # 验证历史序列按照时间升序排列
    historical_times = times[safe]
    adjacent_valid = valid[:, 1:] & valid[:, :-1]

    assert (
        np.diff(historical_times, axis=1)[adjacent_valid] >= 0
    ).all()

    print("历史序列形状：", history.shape)
    print("历史覆盖率：", valid.any(axis=1).mean())
    print("严格历史时间检查：通过")

    return torch.as_tensor(
        history, dtype=torch.long, device=device
    )


# ==========================================
# 2. 批量预测
# ==========================================

@torch.inference_mode()
def predict(model, x_num, x_cat, times,
            histories, rows, batch_size):

    model.eval()
    scores = []

    for batch in rows.split(batch_size):
        logits = model(
            x_num, x_cat, times,
            batch, histories[batch]
        )

        scores.append(torch.sigmoid(logits).cpu().numpy())

    result = np.concatenate(scores).astype(np.float64)

    assert np.isfinite(result).all()

    return result


# ==========================================
# 3. 训练单个时间折
# ==========================================

def run_fold(df, numeric, categorical, fold,
             node_ids, histories, graph_rows, args, device):

    set_seed(SEED)
    start = time.time()

    fold_id = fold["fold"]

    a, b, c = [
        fold[k] for k in ["fit_end", "cal_end", "oof_end"]
    ]

    print("\n" + "=" * 70)
    print("Transformer时间折：", fold_id)
    print("训练数量：", a)
    print("校准数量：", b - a)
    print("折外预测数量：", c - b)

    raw_times = df["TransactionDT"].to_numpy()

    assert raw_times[a - 1] < raw_times[a]
    assert raw_times[b - 1] < raw_times[b]

    # 仅使用本折训练数据计算预处理参数
    x_num, x_cat, config, preprocessing = preprocess(
        numeric, categorical, fold, device
    )

    history_ids = build_history(
        df, fold, node_ids, histories, graph_rows, device
    )

    times = torch.as_tensor(
        raw_times[:c], dtype=torch.long, device=device
    )

    labels = df["isFraud"].to_numpy(dtype=np.int64)
    amount = df["TransactionAmt"].to_numpy(dtype=np.float64)

    y_train = torch.as_tensor(
        labels[:a], dtype=torch.float32, device=device
    )

    encoder_config = {
        **config,
        "embedding_dim": 8,
        "hidden_dim": 128,
        "max_history": 20,
        "num_heads": 4,
        "num_layers": 2,
        "ffn_dim": 512,
        "dropout": 0.15
    }

    model_config = {
        "encoder_config": encoder_config,
        "use_history": True
    }

    # 随机初始化，禁止加载完整训练集预训练权重
    model = FraudTransformer(**model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.001
    )

    criterion = nn.BCEWithLogitsLoss()

    print("模型参数量：", sum(p.numel() for p in model.parameters()))

    # 固定训练轮数
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        permutation = torch.randperm(a, device=device)

        for rows in permutation.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)

            logits = model(
                x_num, x_cat, times,
                rows, history_ids[rows]
            )

            loss = criterion(logits, y_train[rows])

            assert torch.isfinite(loss).item()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item() * len(rows)

        print(f"Epoch {epoch:02d} | Loss {total_loss / a:.6f}")

    # ======================================
    # 4. 校准阈值与折外预测
    # ======================================

    cal_rows = torch.arange(a, b, device=device)
    oof_rows = torch.arange(b, c, device=device)

    cal_scores = predict(
        model, x_num, x_cat, times,
        history_ids, cal_rows, args.batch_size
    )

    threshold = find_thresholds(
        labels[a:b], cal_scores
    )["fpr1"]

    oof_scores = predict(
        model, x_num, x_cat, times,
        history_ids, oof_rows, args.batch_size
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
            "model": "OOF_TRANSFORMER",
            "split": split,
            "epochs": args.epochs,
            "batch_size": args.batch_size
        })

        reports.append(result)

    assert reports[0]["fpr"] <= 0.01 + 1e-12

    # ======================================
    # 5. 合并前三个模型的折外预测
    # ======================================

    output = pd.read_parquet(
        BASE / f"hard_oof_gnn_fold{fold_id}.parquet"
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

    output["OOF_TRANSFORMER"] = oof_scores
    output["threshold_TRANSFORMER"] = threshold
    output["alert_TRANSFORMER"] = oof_scores >= threshold

    alert_columns = [
        "alert_LGB",
        "alert_CAT",
        "alert_GNN",
        "alert_TRANSFORMER"
    ]

    output["four_model_miss_count"] = (
        ~output[alert_columns].astype(bool)
    ).sum(axis=1)

    output["four_model_hard_fraud"] = (
        (output["isFraud"] == 1)
        & (output["four_model_miss_count"] == 4)
    )

    old = int(output["three_model_hard_fraud"].sum())
    new = int(output["four_model_hard_fraud"].sum())

    assert new <= old

    # 保存各折模型和预处理参数
    torch.save({
        "model_state": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "model_config": model_config,
        "preprocessing": preprocessing,
        "fold": fold,
        "threshold": float(threshold),
        "epochs": args.epochs,
        "relation": "E1"
    }, BASE / f"OOF_TRANSFORMER_fold{fold_id}.pt")

    output.to_parquet(
        BASE / f"hard_oof_transformer_fold{fold_id}.parquet"
    )

    pd.DataFrame(reports).to_csv(
        BASE / f"hard_oof_transformer_report_fold{fold_id}.csv",
        index=False
    )

    print(pd.DataFrame(reports).round(6).to_string(index=False))
    print("三个模型共同漏报：", old)
    print("四个模型共同漏报：", new)
    print("Transformer额外识别：", old - new)
    print("当前折耗时：", round(time.time() - start, 2), "秒")
    print("当前折保存成功")


# ==========================================
# 6. 汇总四个模型的折外预测
# ==========================================

def summarize(df, folds):
    paths = [
        BASE / f"hard_oof_transformer_fold{i}.parquet"
        for i in range(1, 4)
    ]

    if not all(p.exists() for p in paths):
        print("部分时间折尚未完成")
        return

    frames = []

    for fold, path in zip(folds, paths):
        frame = pd.read_parquet(path)

        expected_ids = df.iloc[
            fold["oof_start"]:fold["oof_end"]
        ]["TransactionID"].to_numpy()

        assert np.array_equal(frame.index.to_numpy(), expected_ids)

        frames.append(frame)

    output = pd.concat(frames)

    assert output.index.is_unique
    assert len(output) == 212595
    assert output["isFraud"].sum() == 8305
    assert output["allowed_for_expert_training"].all()

    reports = pd.concat([
        pd.read_csv(
            BASE / f"hard_oof_transformer_report_fold{i}.csv"
        )
        for i in range(1, 4)
    ], ignore_index=True)

    assert reports["epochs"].nunique() == 1
    assert reports["batch_size"].nunique() == 1

    fraud = output["isFraud"] == 1
    normal = output["isFraud"] == 0
    count = output["four_model_miss_count"]

    distribution = pd.DataFrame([
        {
            "miss_count": k,
            "fraud_count": int((fraud & (count == k)).sum()),
            "normal_count": int((normal & (count == k)).sum()),
            "fraud_ratio": (fraud & (count == k)).sum() / fraud.sum()
        }
        for k in range(5)
    ])

    output.to_parquet(
        BASE / "hard_oof_transformer_scores.parquet"
    )

    reports.to_csv(
        BASE / "hard_oof_transformer_report.csv", index=False
    )

    distribution.to_csv(
        BASE / "hard_oof_transformer_distribution.csv", index=False
    )

    old = int(output["three_model_hard_fraud"].sum())
    new = int(output["four_model_hard_fraud"].sum())

    print("\n" + "=" * 90)
    print("Transformer时序折外评价")

    print(reports[[
        "fold", "split", "ap", "precision",
        "recall", "fpr", "amount_recall", "tp", "fp"
    ]].round(6).to_string(index=False))

    print("\n四个模型困难样本分布")
    print(distribution.round(6).to_string(index=False))

    print("\n折外交易数量：", len(output))
    print("折外欺诈数量：", fraud.sum())
    print("两个模型共同漏报：", output["tree_hard_fraud"].sum())
    print("三个模型共同漏报：", old)
    print("四个模型共同漏报：", new)
    print("Transformer额外识别：", old - new)

    print("未使用完整训练集预训练权重")
    print("未使用外部验证集及测试集标签")
    print("尚未训练困难样本专家")
    print("所有结果保存成功")


# ==========================================
# 7. 主程序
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
        (BASE / "transformer_sequence_metadata.json").read_text()
    )

    assert metadata["relations"] == ["E1", "E4", "E6"]

    node_ids = np.load(BASE / "gnn_node_transaction_ids.npy")
    node_split = np.load(BASE / "gnn_node_split.npy")

    histories = np.load(
        BASE / "transformer_history_ids.npy",
        mmap_mode="r"
    )

    index = pd.Index(node_ids)
    assert index.is_unique

    graph_rows = index.get_indexer(df["TransactionID"])

    assert (graph_rows >= 0).all()
    assert (node_split[graph_rows] == 0).all()
    assert histories.shape == (len(node_ids), 3, 20)

    for fold in folds:
        if args.fold and args.fold != fold["fold"]:
            continue

        run_fold(
            df, numeric, categorical, fold,
            node_ids, histories, graph_rows,
            args, device
        )

        torch.cuda.empty_cache()

    summarize(df, folds)


if __name__ == "__main__":
    main()