import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

from sklearn.metrics import average_precision_score

from transformer_input_encoder import (
    TransactionTransformer, load_sequence_data
)
from hard_expert_lightgbm import prepare_data
from hard_expert_freeze import (
    budget_threshold, classification_metrics
)
from gnn_mlp_baseline import find_thresholds

BASE = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 512

EXPERIMENTS = {
    "DEEP_RAW": ("full", "raw"),
    "DEEP_CURRENT": ("full", "current"),
    "DEEP_HISTORY": ("full", "history"),
    "DEEP_COMBINED": ("full", "combined"),
    "SMALL_RAW": ("small", "raw"),
    "SMALL_DEEP": ("small", "combined")
}


# 1. 加载自监督预训练编码器
def load_encoder():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    data = load_sequence_data(device)

    checkpoint = torch.load(
        BASE / "GEN_E1_pretrained.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["encoder_config"] == data["model_config"]
    assert data["relations"][0] == "E1"

    encoder = TransactionTransformer(
        **checkpoint["encoder_config"]
    ).to(device)

    encoder.load_state_dict(
        checkpoint["encoder_state"], strict=True
    )
    encoder.requires_grad_(False)
    encoder.eval()

    return encoder, data


# 2. 提取当前交易与历史行为特征
@torch.inference_mode()
def extract_embeddings(encoder, data, ids, expected_rows):
    rows = pd.Index(data["node_ids"]).get_indexer(ids)

    assert (rows >= 0).all()
    assert np.isin(rows, expected_rows).all()
    assert len(np.unique(rows)) == len(rows)

    rows = torch.as_tensor(
        rows, dtype=torch.long,
        device=data["x_num"].device
    )

    output = []

    for i, batch in enumerate(rows.split(BATCH_SIZE)):
        current = encoder.input_encoder.transaction_encoder(
            data["x_num"][batch],
            data["x_cat"][batch]
        )

        history = encoder(
            data["x_num"], data["x_cat"],
            data["times"],
            data["history_ids"][batch, 0, :]
        )

        combined = torch.cat([current, history], dim=1)
        output.append(combined.cpu().numpy())

        if (i + 1) % 100 == 0:
            print("已提取交易表示：", min(
                (i + 1) * BATCH_SIZE, len(rows)
            ))

    result = np.concatenate(output).astype(np.float32)

    assert result.shape == (len(ids), 256)
    assert np.isfinite(result).all()

    return result


# 3. 构建原始训练特征
def build_raw_train(numeric, categorical, cat_cols, vocab):
    cat = pd.DataFrame({
        col: pd.Categorical(
            categorical[col], categories=vocab[col]
        )
        for col in cat_cols
    }, index=numeric.index)

    return pd.concat([numeric, cat], axis=1)


# 4. 特征层拼接
def augment(x, embeddings, mode):
    if mode == "raw":
        return x

    if mode == "current":
        columns = np.arange(128)
    elif mode == "history":
        columns = np.arange(128, 256)
    elif mode == "combined":
        columns = np.arange(256)
    else:
        raise ValueError(mode)

    deep = pd.DataFrame(
        embeddings[:, columns],
        index=x.index,
        columns=[f"deep_{i:03d}" for i in columns]
    )

    result = pd.concat([x, deep], axis=1)
    assert len(result) == len(x)

    return result


# 5. 加载固定的4000笔困难样本名单
def load_small_rows(train):
    sample = pd.read_parquet(
        BASE / "hard_expert_train_4000.parquet"
    )

    assert len(sample) == 4000
    assert sample.index.is_unique
    assert sample["isFraud"].sum() == 1000
    assert sample["allowed_for_expert_training"].all()

    rows = pd.Index(
        train["TransactionID"]
    ).get_indexer(sample.index)

    assert (rows >= 0).all()

    assert np.array_equal(
        train.iloc[rows]["isFraud"].to_numpy(),
        sample["isFraud"].to_numpy()
    )

    return rows


# 6. 定义LightGBM
def build_model(scale):
    if scale == "full":
        params = dict(
            n_estimators=800,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            reg_lambda=1.0,
            subsample=0.85
        )
    else:
        # 与之前HARD_LGB保持相同主要配置
        params = dict(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=40,
            reg_alpha=1.0,
            reg_lambda=5.0,
            subsample=0.8
        )

    return lgb.LGBMClassifier(
        objective="binary",
        **params,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=10,
        verbosity=-1
    )


# 7. 训练并保存单个模型
def train_model(name, scale, mode, x_train, y_train,
                x_val, z_train, z_val, small_rows, cat_cols):
    start = time.time()

    rows = (
        small_rows if scale == "small"
        else np.arange(len(x_train))
    )

    x = augment(
        x_train.iloc[rows], z_train[rows], mode
    )
    y = y_train[rows]
    validation = augment(x_val, z_val, mode)

    assert list(x.columns) == list(validation.columns)

    print("\n" + "=" * 65)
    print("当前模型：", name)
    print("训练数量：", len(x))
    print("欺诈数量：", y.sum())
    print("输入维度：", x.shape[1])

    model = build_model(scale)
    model.fit(x, y, categorical_feature=cat_cols)

    train_score = model.predict_proba(x)[:, 1]
    score = model.predict_proba(validation)[:, 1]

    assert np.isfinite(score).all()

    path = BASE / f"{name}_model.txt"
    model.booster_.save_model(str(path))

    restored = lgb.Booster(model_file=str(path))
    restored_score = restored.predict(validation)

    gap = float(np.max(np.abs(score - restored_score)))
    assert gap < 1e-8

    # 检查深度特征是否被树模型实际使用
    importance = pd.DataFrame({
        "feature": x.columns,
        "gain": model.booster_.feature_importance(
            importance_type="gain"
        )
    }).sort_values("gain", ascending=False)

    importance.to_csv(
        BASE / f"{name}_importance.csv", index=False
    )

    deep = importance["feature"].str.startswith("deep_")
    total_gain = importance["gain"].sum()

    summary = {
        "model": name,
        "scale": scale,
        "mode": mode,
        "train_count": len(x),
        "feature_count": x.shape[1],
        "train_ap": average_precision_score(y, train_score),
        "used_deep_features": int(
            (deep & (importance["gain"] > 0)).sum()
        ),
        "deep_gain_share": (
            importance.loc[deep, "gain"].sum()
            / max(total_gain, 1e-12)
        ),
        "reload_gap": gap,
        "seconds": time.time() - start
    }

    print("训练集AP：", summary["train_ap"])
    print("深度特征使用数量：", summary["used_deep_features"])
    print("深度特征Gain占比：", summary["deep_gain_share"])
    print("模型重新加载检查：通过")

    return restored_score, summary


# 8. 统一评价
def evaluate_models(val, scores):
    y = val["y"]
    amount = val["amount"]
    dev = val["dev"]
    base = val["base_alert"]
    original = val["original_alert"]
    residual_dev = dev & ~base

    reports = []
    thresholds = []

    for name, score in scores.items():
        standalone_threshold = float(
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
            "standalone_threshold": standalone_threshold,
            "base_threshold": val["base_threshold"],
            "expert_threshold": expert_threshold
        })

        for decision, pred in [
            ("standalone", score >= standalone_threshold),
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
                    "score_ap": average_precision_score(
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

                if decision == "cascade":
                    result["extra_tp"] = int(
                        (mask & (y == 1) & extra).sum()
                    )
                    result["extra_fp"] = int(
                        (mask & (y == 0) & extra).sum()
                    )

                if split == "dev":
                    assert result["fpr"] <= 0.01 + 1e-12

                reports.append(result)

    report = pd.DataFrame(reports)
    report["net_tp"] = report["new_tp"] - report["lost_tp"]

    report.to_csv(
        BASE / "longtail_deep_comparison.csv", index=False
    )
    pd.DataFrame(thresholds).to_csv(
        BASE / "longtail_deep_thresholds.csv", index=False
    )

    columns = [
        "model", "score_ap", "residual_ap",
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


# 9. 深度特征增量价值消融
def ablation(report):
    pairs = [
        ("当前交易表示", "DEEP_RAW", "DEEP_CURRENT", "standalone"),
        ("历史行为表示", "DEEP_RAW", "DEEP_HISTORY", "standalone"),
        ("全部深度表示", "DEEP_RAW", "DEEP_COMBINED", "standalone"),
        ("历史表示增量", "DEEP_CURRENT", "DEEP_COMBINED", "standalone"),
        ("当前表示增量", "DEEP_HISTORY", "DEEP_COMBINED", "standalone"),
        ("小样本深度增强", "SMALL_RAW", "SMALL_DEEP", "cascade")
    ]

    results = []

    for experiment, control, treatment, decision in pairs:
        for split in ["dev", "check"]:
            part = report[
                (report["split"] == split)
                & (report["decision"] == decision)
            ].set_index("model")

            a, b = part.loc[control], part.loc[treatment]

            results.append({
                "experiment": experiment,
                "split": split,
                "delta_ap": b["score_ap"] - a["score_ap"],
                "delta_residual_ap": (
                    b["residual_ap"] - a["residual_ap"]
                ),
                "delta_tp": b["tp"] - a["tp"],
                "delta_fp": b["fp"] - a["fp"],
                "delta_hard4": (
                    b["hard4_detected"] - a["hard4_detected"]
                ),
                "delta_amount_recall": (
                    b["amount_recall"] - a["amount_recall"]
                )
            })

    result = pd.DataFrame(results)
    result.to_csv(
        BASE / "longtail_deep_ablation.csv", index=False
    )

    print("\n深度特征增量价值消融：")
    print(result.round(6).to_string(index=False))


# 10. 主程序
def main():
    start = time.time()
    torch.set_num_threads(10)

    (
        train, numeric, categorical, cat_cols,
        vocab, x_val, val, previous
    ) = prepare_data()

    x_train = build_raw_train(
        numeric, categorical, cat_cols, vocab
    )
    y_train = train["isFraud"].to_numpy()

    assert x_train.shape == (354324, 432)
    assert x_val.shape == (118108, 432)
    assert y_train.sum() == 11988
    assert list(x_train.columns) == list(x_val.columns)

    train_ids = train["TransactionID"].to_numpy()
    val_ids = previous.index.to_numpy()

    assert pd.Index(train_ids).intersection(
        pd.Index(val_ids)
    ).empty

    encoder, data = load_encoder()

    print("\n开始提取原始训练集深度特征")
    z_train = extract_embeddings(
        encoder, data, train_ids, data["train_rows"]
    )

    print("\n开始提取验证集深度特征")
    z_val = extract_embeddings(
        encoder, data, val_ids, data["val_rows"]
    )

    # 保存特征，后续不需要重复运行Transformer
    np.savez(
        BASE / "longtail_deep_embeddings.npz",
        train_ids=train_ids,
        val_ids=val_ids,
        train_embeddings=z_train,
        val_embeddings=z_val
    )

    print("训练集Embedding：", z_train.shape)
    print("验证集Embedding：", z_val.shape)

    del encoder, data
    torch.cuda.empty_cache()

    small_rows = load_small_rows(train)
    scores = {}
    summaries = []

    for name, (scale, mode) in EXPERIMENTS.items():
        score, summary = train_model(
            name, scale, mode,
            x_train, y_train, x_val,
            z_train, z_val, small_rows, cat_cols
        )

        scores[name] = score
        summaries.append(summary)

    # 与之前最强的基础模型进行比较
    for name in ["SOFT_BEST", "LGB", "CAT_D"]:
        scores[name] = previous[name].to_numpy(
            dtype=np.float64
        )

    report = evaluate_models(val, scores)
    ablation(report)

    # 只根据开发集选择候选基础模型
    candidates = report[
        (report["split"] == "dev")
        & (report["decision"] == "standalone")
        & report["model"].isin([
            "DEEP_RAW", "DEEP_CURRENT",
            "DEEP_HISTORY", "DEEP_COMBINED"
        ])
    ].sort_values(
        ["tp", "fp", "amount_recall"],
        ascending=[False, True, False]
    )

    best = candidates.iloc[0]

    print("\n开发集最佳深度实验方案：", best["model"])

    baseline = report[
        (report["split"] == "dev")
        & (report["decision"] == "standalone")
        & (report["model"] == "SOFT_BEST")
    ].iloc[0]

    selected = (
        best["model"] if best["tp"] > baseline["tp"]
        else "SOFT_BEST"
    )

    print("开发集最终选定方案：", selected)

    (BASE / "longtail_deep_selected.txt").write_text(
        selected, encoding="utf-8"
    )

    # 保留前一节对比学习结果
    output = pd.read_parquet(
        BASE / "longtail_contrastive_val_scores.parquet"
    )

    assert output.index.is_unique
    assert len(output) == len(previous)
    assert output.index.difference(previous.index).empty

    output = output.loc[previous.index].copy()

    for col in ["isFraud", "TransactionDT", "TransactionAmt"]:
        assert np.array_equal(output[col], previous[col])

    for name, score in scores.items():
        output[name] = score

    output.to_parquet(
        BASE / "longtail_deep_val_scores.parquet"
    )

    summary = pd.DataFrame(summaries)
    summary.to_csv(
        BASE / "longtail_deep_training_summary.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("Transformer深度特征增强LightGBM实验完成")
    print(summary.round(6).to_string(index=False))

    print("专项专家训练样本仍为4000")
    print("深度编码器没有进行监督微调")
    print("没有使用验证集标签训练树模型")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()