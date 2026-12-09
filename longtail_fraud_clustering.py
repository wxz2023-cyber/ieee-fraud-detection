import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.stats import spearmanr

from transformer_input_encoder import (
    TransactionTransformer,
    load_sequence_data
)

BASE = Path(__file__).resolve().parent
SEED = 42
BATCH_SIZE = 512
MAIN_K = 16
K_VALUES = [8, 16, 24, 32]
NORMAL_COUNT = 12000


# 1. 加载原始训练集内部的折外预测

def load_oof():
    df = pd.read_parquet(
        BASE / "hard_oof_transformer_scores.parquet"
    )

    raw = pd.read_parquet(
        BASE / "train_split.parquet",
        columns=["TransactionID", "TransactionDT", "isFraud"]
    ).set_index("TransactionID")

    assert df.index.is_unique
    assert raw.index.is_unique
    assert len(df) == 212595
    assert df["isFraud"].sum() == 8305
    assert df["allowed_for_expert_training"].all()
    assert df.index.difference(raw.index).empty

    for col in ["TransactionDT", "isFraud"]:
        assert np.array_equal(
            df[col].to_numpy(),
            raw.loc[df.index, col].to_numpy()
        )

    df = df.copy()
    df["miss_count"] = df["four_model_miss_count"]
    df["hard_fraud"] = (
        (df["isFraud"] == 1) & (df["miss_count"] == 4)
    )

    fraud = df[df["isFraud"] == 1].copy()
    normal = df[df["isFraud"] == 0].sample(
        n=NORMAL_COUNT, random_state=SEED
    ).copy()

    assert fraud["hard_fraud"].sum() == 3670

    print("折外欺诈数量：", len(fraud))
    print("四模型共同漏报：", fraud["hard_fraud"].sum())
    print("正常交易参考样本：", len(normal))
    print("样本来源检查：通过")

    return fraud, normal


# 2. 加载生成式预训练编码器

def load_encoder(device):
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


# 3. 提取256维交易表示

@torch.inference_mode()
def extract_embeddings(sample, encoder, data):
    rows = pd.Index(data["node_ids"]).get_indexer(sample.index)

    assert (rows >= 0).all()
    assert np.isin(rows, data["train_rows"]).all()

    device = data["x_num"].device
    rows = torch.as_tensor(
        rows, dtype=torch.long, device=device
    )

    results = []

    for batch in rows.split(BATCH_SIZE):
        # 当前交易表示：128维
        current = encoder.input_encoder.transaction_encoder(
            data["x_num"][batch],
            data["x_cat"][batch]
        )

        # E1历史交易表示：128维
        history = encoder(
            data["x_num"],
            data["x_cat"],
            data["times"],
            data["history_ids"][batch, 0, :]
        )

        combined = torch.cat(
            [current, history], dim=1
        )

        results.append(combined.cpu().numpy())

    embeddings = np.concatenate(results, axis=0)

    assert embeddings.shape == (len(sample), 256)
    assert np.isfinite(embeddings).all()

    # 分别归一化两个表示，避免其中一个主导距离
    current = normalize(embeddings[:, :128])
    history = normalize(embeddings[:, 128:])

    embeddings = np.concatenate(
        [current, history], axis=1
    ) / np.sqrt(2)

    return embeddings.astype(np.float32)


# 4. PCA降维

def reduce_dimensions(fraud_embeddings, normal_embeddings):
    pca = PCA(
        n_components=32,
        random_state=SEED
    )

    # 只使用原始训练集内部的欺诈表示拟合PCA
    fraud_z = pca.fit_transform(fraud_embeddings)
    normal_z = pca.transform(normal_embeddings)

    print("\nPCA累计解释方差：",
          pca.explained_variance_ratio_.sum())

    return pca, fraud_z, normal_z


# 5. 比较不同聚类数量

def run_clustering(z):
    results = []
    models = {}

    for k in K_VALUES:
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED
        )

        labels = model.fit_predict(z)

        # 使用不同随机种子检查聚类稳定性
        alternative = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=123
        ).fit_predict(z)

        counts = np.bincount(labels, minlength=k)

        result = {
            "k": k,
            "silhouette": silhouette_score(
                z, labels,
                sample_size=min(3000, len(z)),
                random_state=SEED
            ),
            "stability_ari": adjusted_rand_score(
                labels, alternative
            ),
            "inertia": model.inertia_,
            "min_cluster_size": counts.min(),
            "max_cluster_size": counts.max()
        }

        results.append(result)
        models[k] = model

        print("\n聚类数量：", k)
        print(result)

    report = pd.DataFrame(results)
    report.to_csv(
        BASE / "longtail_clustering_comparison.csv",
        index=False
    )

    print("\n聚类质量对比：")
    print(report.round(6).to_string(index=False))

    # 固定16簇作为主分析，其他K作为敏感性分析
    return models


# 6. 统计各个欺诈簇

def cluster_report(fraud, normal, fraud_z, normal_z, model):
    fraud = fraud.copy()
    normal = normal.copy()

    fraud["cluster"] = model.predict(fraud_z)
    normal["cluster"] = model.predict(normal_z)

    fraud_distance = model.transform(fraud_z)
    normal_distance = model.transform(normal_z)

    fraud["cluster_distance"] = fraud_distance.min(axis=1)
    normal["cluster_distance"] = normal_distance.min(axis=1)

    report = fraud.groupby("cluster").agg(
        fraud_count=("isFraud", "size"),
        hard_count=("hard_fraud", "sum"),
        mean_miss_count=("miss_count", "mean"),
        mean_amount=("TransactionAmt", "mean"),
        median_fraud_distance=("cluster_distance", "median")
    )

    report["normal_reference_count"] = (
        normal.groupby("cluster").size()
        .reindex(report.index, fill_value=0)
    )

    report["median_normal_distance"] = (
        normal.groupby("cluster")["cluster_distance"]
        .median().reindex(report.index)
    )

    report["hard_rate"] = (
        report["hard_count"] / report["fraud_count"]
    )

    report["fraud_share"] = report["fraud_count"] / len(fraud)

    report["hard_share"] = (
        report["hard_count"] / fraud["hard_fraud"].sum()
    )

    # 大于1表示困难欺诈在该簇中相对集中
    report["hard_enrichment"] = (
        report["hard_share"] / report["fraud_share"]
    )

    report = report.sort_values(
        "fraud_count", ascending=False
    )

    # 频率与共同漏报率的相关性
    rho, pvalue = spearmanr(
        report["fraud_count"], report["hard_rate"]
    )

    report.to_csv(
        BASE / "longtail_cluster_report.csv"
    )

    fraud.to_parquet(
        BASE / "longtail_fraud_clusters.parquet"
    )

    normal.to_parquet(
        BASE / "longtail_normal_reference.parquet"
    )

    print("\n各欺诈模式统计：")
    print(report.round(6).to_string())

    print("\n最大簇数量：", report["fraud_count"].max())
    print("最小簇数量：", report["fraud_count"].min())
    print("前三大簇欺诈占比：",
          report["fraud_share"].head(3).sum())
    print("频率与漏报率Spearman相关系数：", rho)
    print("探索性P值：", pvalue)

    return fraud, normal, report


# 7. 检查欺诈模式在三个时间折的分布

def temporal_analysis(fraud):
    report = fraud.groupby(
        ["fold", "cluster"]
    ).agg(
        fraud_count=("isFraud", "size"),
        hard_count=("hard_fraud", "sum")
    ).reset_index()

    report["hard_rate"] = (
        report["hard_count"] / report["fraud_count"]
    )

    report.to_csv(
        BASE / "longtail_cluster_temporal_report.csv",
        index=False
    )

    print("\n各时间折欺诈模式数量：")

    print(pd.crosstab(
        fraud["cluster"], fraud["fold"]
    ))

    print("\n各时间折共同漏报率：")

    print(report.pivot(
        index="cluster",
        columns="fold",
        values="hard_rate"
    ).round(4))


# 8. 检查不同K下的长尾现象是否稳定

def sensitivity_analysis(fraud, z, models):
    results = []

    for k, model in models.items():
        temp = fraud[["hard_fraud"]].copy()
        temp["cluster"] = model.predict(z)

        summary = temp.groupby("cluster").agg(
            count=("hard_fraud", "size"),
            hard_rate=("hard_fraud", "mean")
        )

        rho, _ = spearmanr(
            summary["count"], summary["hard_rate"]
        )

        results.append({
            "k": k,
            "frequency_hard_rate_rho": rho,
            "max_min_size_ratio": (
                summary["count"].max()
                / summary["count"].min()
            ),
            "min_hard_rate": summary["hard_rate"].min(),
            "max_hard_rate": summary["hard_rate"].max()
        })

    result = pd.DataFrame(results)

    result.to_csv(
        BASE / "longtail_cluster_sensitivity.csv",
        index=False
    )

    print("\n不同聚类数量的敏感性分析：")
    print(result.round(6).to_string(index=False))


def main():
    start = time.time()
    torch.set_num_threads(10)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    fraud, normal = load_oof()
    encoder, data = load_encoder(device)

    fraud_embeddings = extract_embeddings(
        fraud, encoder, data
    )

    normal_embeddings = extract_embeddings(
        normal, encoder, data
    )

    print("\n欺诈Embedding：", fraud_embeddings.shape)
    print("正常Embedding：", normal_embeddings.shape)

    pca, fraud_z, normal_z = reduce_dimensions(
        fraud_embeddings, normal_embeddings
    )

    models = run_clustering(fraud_z)
    model = models[MAIN_K]

    fraud, normal, report = cluster_report(
        fraud, normal, fraud_z, normal_z, model
    )

    temporal_analysis(fraud)
    sensitivity_analysis(fraud, fraud_z, models)

    # 保存后续均衡抽样所需的表示
    np.savez_compressed(
        BASE / "longtail_cluster_embeddings.npz",
        fraud_ids=fraud.index.to_numpy(),
        fraud_embeddings=fraud_embeddings,
        fraud_pca=fraud_z,
        normal_ids=normal.index.to_numpy(),
        normal_embeddings=normal_embeddings,
        normal_pca=normal_z
    )

    joblib.dump({
        "pca": pca,
        "kmeans": model,
        "main_k": MAIN_K,
        "normalization": "separate_l2"
    }, BASE / "longtail_cluster_model.joblib")

    print("\n" + "=" * 70)
    print("困难欺诈模式聚类完成")
    print("分析欺诈样本：", len(fraud))
    print("共同漏报欺诈：", fraud["hard_fraud"].sum())
    print("主要聚类数量：", MAIN_K)
    print("没有重新训练Transformer")
    print("没有增加专家监督训练样本")
    print("没有使用验证集标签进行聚类")
    print("独立测试集未参与实验")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果已保存")


if __name__ == "__main__":
    main()