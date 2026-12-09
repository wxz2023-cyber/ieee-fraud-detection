import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader


BASE_DIR = Path(__file__).resolve().parent

MAX_NEIGHBORS = 20
MIN_CATEGORY_FREQ = 5

EMBEDDING_DIM = 8
CHUNK_SIZE = 8192


# ==================================================
# 1. 构建之前使用过的6个金额特征
# ==================================================

def build_amount_features(data):

    amount = data["TransactionAmt"].astype("float64")

    features = pd.DataFrame(index=data.index)

    features["amt_log"] = np.log1p(amount)

    features["amt_bin"] = pd.cut(
        amount,
        bins=[
            0, 10, 25, 50, 100,
            250, 500, 1000, np.inf
        ],
        labels=False,
        right=False
    )

    milli = np.rint(amount * 1000)

    features["amt_fraction"] = (
        milli % 1000
    ) / 1000

    features["amt_has_subcent"] = (
        (milli % 10 != 0)
        .astype("float32")
        .where(amount.notna())
    )

    features["amt_mod10"] = (
        milli % 10000
    ) / 1000

    features["amt_mod100"] = (
        milli % 100000
    ) / 1000

    return features


# ==================================================
# 2. 读取之前保存的历史行为特征
# ==================================================

def load_history(transaction_ids):

    train_history = pd.read_parquet(
        BASE_DIR / "v9_train_history_features.parquet"
    )

    val_history = pd.read_parquet(
        BASE_DIR / "v9_val_history_features.parquet"
    )

    history = pd.concat(
        [train_history, val_history],
        ignore_index=True
    )

    history = history.set_index("TransactionID")

    assert history.index.is_unique

    assert len(history) == len(transaction_ids)

    assert history.index.difference(
        pd.Index(transaction_ids)
    ).empty

    history = history.loc[transaction_ids]

    cols = [
        col for col in history.columns
        if col.startswith("E1_")
    ]

    assert len(cols) == 8

    return history[cols].reset_index(drop=True)


# ==================================================
# 3. 构建446维交易特征矩阵
# ==================================================

def load_transaction_features(graph):

    train = pd.read_parquet(
        BASE_DIR / "train_split.parquet"
    )

    val = pd.read_parquet(
        BASE_DIR / "val_split.parquet"
    )

    assert train.columns.equals(val.columns)

    assert train["TransactionID"].is_unique
    assert val["TransactionID"].is_unique

    assert not train["TransactionID"].isin(
        val["TransactionID"]
    ).any()

    assert (
        train["TransactionDT"].max()
        < val["TransactionDT"].min()
    )

    train["_split"] = 0
    val["_split"] = 1

    data = pd.concat(
        [train, val],
        ignore_index=True
    )

    del train, val

    data = data.set_index("TransactionID")

    assert data.index.is_unique

    transaction_ids = graph["transaction_ids"]

    assert len(data) == len(transaction_ids)

    assert data.index.difference(
        pd.Index(transaction_ids)
    ).empty

    # 严格按照图节点编号重新排列数据
    data = data.loc[transaction_ids]

    assert np.array_equal(
        data["TransactionDT"].to_numpy(),
        graph["transaction_times"]
    )

    split = data.pop("_split").to_numpy(
        dtype="int8"
    )

    assert np.array_equal(
        split == 0,
        graph["train_mask"]
    )

    assert np.array_equal(
        split == 1,
        graph["val_mask"]
    )

    y = data.pop("isFraud").to_numpy(
        dtype="int8"
    )

    assert np.isin(y, [0, 1]).all()

    X_raw = data.reset_index(drop=True)

    assert X_raw.shape[1] == 432

    # 识别类别型特征
    categorical_cols = [

        col for col in X_raw.columns

        if pd.api.types.is_string_dtype(
            X_raw[col].dtype
        )

        or isinstance(
            X_raw[col].dtype,
            pd.CategoricalDtype
        )
    ]

    # 将具有类别含义的数字字段加入类别特征
    for col in [
        "card1", "card2", "card3",
        "card5", "addr1", "addr2"
    ]:

        if (
            col in X_raw.columns
            and col not in categorical_cols
        ):

            categorical_cols.append(col)

    amount_features = build_amount_features(
        X_raw
    )

    history = load_history(
        transaction_ids
    )

    X = pd.concat(

        [
            X_raw,
            amount_features,
            history
        ],

        axis=1
    )

    assert X.shape[1] == 446

    assert X.columns.is_unique

    numeric_cols = [

        col for col in X.columns

        if col not in categorical_cols
    ]

    return (
        X,
        y,
        split,
        numeric_cols,
        categorical_cols
    )


# ==================================================
# 4. 处理数值特征
# ==================================================

def encode_numeric_features(
    X,
    numeric_cols,
    train_mask
):

    statistics = []

    dropped_cols = []

    # 只使用训练集计算标准化参数
    for col in numeric_cols:

        values = pd.to_numeric(
            X[col],
            errors="raise"
        ).to_numpy(
            dtype="float64",
            na_value=np.nan
        )

        train_values = values[train_mask]

        observed = train_values[
            np.isfinite(train_values)
        ]

        # 训练集中完全没有有效数值的字段暂时排除
        if len(observed) == 0:

            dropped_cols.append(col)

            continue

        mean = float(observed.mean())

        std = float(observed.std())

        if not np.isfinite(std) or std < 1e-8:

            std = 1.0

        statistics.append({

            "feature": col,

            "mean": mean,

            "std": std
        })

    n = len(X)
    d = len(statistics)

    assert d > 0

    # 前d列：标准化数值
    # 后d列：缺失值标记
    encoded = np.lib.format.open_memmap(

        BASE_DIR / "gnn_x_num.npy",

        mode="w+",

        dtype="float32",

        shape=(n, 2 * d)
    )

    for j, stat in enumerate(statistics):

        col = stat["feature"]

        values = pd.to_numeric(

            X[col],

            errors="raise"

        ).to_numpy(

            dtype="float64",

            na_value=np.nan
        )

        missing = ~np.isfinite(values)

        z = np.zeros(
            n,
            dtype="float64"
        )

        observed = ~missing

        z[observed] = (

            values[observed]
            - stat["mean"]

        ) / stat["std"]

        # 限制极端标准化数值，改善初始训练稳定性
        z = np.clip(z, -10, 10)

        assert np.isfinite(z).all()

        encoded[:, j] = z.astype("float32")

        encoded[:, d + j] = missing.astype(
            "float32"
        )

    encoded.flush()

    shape = encoded.shape

    del encoded

    print("保留的数值特征数量：", d)

    print("排除的全缺失数值特征：", dropped_cols)

    print("数值张量维度：", shape)

    return {

        "statistics": statistics,

        "dropped_columns": dropped_cols,

        "numeric_dim": 2 * d,

        "feature_names": [

            item["feature"]

            for item in statistics

        ] + [

            item["feature"] + "_missing"

            for item in statistics
        ],

        "clip_min": -10,

        "clip_max": 10
    }


# ==================================================
# 5. 处理类别特征
# ==================================================

def encode_categorical_features(
    X,
    categorical_cols,
    train_mask
):

    n = len(X)
    d = len(categorical_cols)

    encoded = np.lib.format.open_memmap(

        BASE_DIR / "gnn_x_cat.npy",

        mode="w+",

        dtype="int32",

        shape=(n, d)
    )

    metadata = []

    for j, col in enumerate(categorical_cols):

        values = X[col].astype("string")

        train_values = values.iloc[
            np.flatnonzero(train_mask)
        ]

        # 只使用训练集建立类别词表
        counts = train_values.value_counts()

        retained = counts[
            counts >= MIN_CATEGORY_FREQ
        ].index.tolist()

        # 0：缺失
        # 1：未知类别或低频类别
        # 2及以上：训练集保留的类别
        vocabulary = {

            str(value): index + 2

            for index, value in enumerate(
                retained
            )
        }

        missing = values.isna().to_numpy()

        mapped = values.map(vocabulary)

        codes = mapped.fillna(
            1
        ).to_numpy(dtype="int32")

        codes[missing] = 0

        cardinality = len(vocabulary) + 2

        assert codes.min() >= 0

        assert codes.max() < cardinality

        encoded[:, j] = codes

        metadata.append({

            "feature": col,

            "cardinality": cardinality,

            "vocabulary": vocabulary,

            "train_missing_rate": float(

                (codes[train_mask] == 0).mean()
            ),

            "val_missing_rate": float(

                (codes[~train_mask] == 0).mean()
            ),

            "train_unknown_or_rare_rate": float(

                (codes[train_mask] == 1).mean()
            ),

            "val_unknown_or_rare_rate": float(

                (codes[~train_mask] == 1).mean()
            )
        })

        print(

            col,

            "类别词表大小：",

            cardinality
        )

    encoded.flush()

    print("类别张量维度：", encoded.shape)

    del encoded

    return metadata


# ==================================================
# 6. 构建全部交易的严格时序邻居索引
# ==================================================

def build_neighbor_tensor(graph):

    relations = graph["relation_names"].tolist()

    times = graph["transaction_times"]

    train_mask = graph["train_mask"]

    n = len(times)
    r = len(relations)

    assert np.all(times[1:] >= times[:-1])

    # 使用磁盘映射，避免一次性分配大量内存
    neighbors = np.lib.format.open_memmap(

        BASE_DIR / "gnn_neighbors.npy",

        mode="w+",

        dtype="int32",

        shape=(n, r, MAX_NEIGHBORS)
    )

    neighbors[:] = -1

    # 保存每个交易在每种关系下
    # 尚未截断的真实历史邻居次数
    past_counts = np.zeros(

        (n, r),

        dtype="int32"
    )

    offsets = np.arange(
        1,
        MAX_NEIGHBORS + 1
    )

    report = []

    for j, relation in enumerate(relations):

        print("=" * 60)
        print("正在构建邻居张量：", relation)

        entity_ids = graph[
            f"{relation}_entity_ids"
        ]

        indptr = graph[
            f"{relation}_indptr"
        ]

        edge_rows = graph[
            f"{relation}_edge_rows"
        ]

        edge_times = graph[
            f"{relation}_edge_times"
        ]

        assert indptr[-1] == len(edge_rows)

        assert np.array_equal(

            edge_times,

            times[edge_rows]
        )

        assert np.array_equal(

            np.sort(edge_rows),

            np.flatnonzero(entity_ids >= 0)
        )

        edge_entities = entity_ids[
            edge_rows
        ]

        assert np.array_equal(

            edge_entities,

            np.repeat(

                np.arange(len(indptr) - 1),

                np.diff(indptr)
            )
        )

        if len(edge_rows) == 0:

            continue

        same_entity = (

            edge_entities[1:]
            == edge_entities[:-1]
        )

        assert np.all(

            edge_times[1:][same_entity]

            >= edge_times[:-1][same_entity]
        )

        positions = np.arange(
            len(edge_rows),
            dtype="int64"
        )

        # 同一个实体、同一个时间戳
        # 必须拥有相同的历史结束位置
        new_block = np.r_[

            True,

            (

                edge_entities[1:]
                != edge_entities[:-1]

            )

            |

            (

                edge_times[1:]
                != edge_times[:-1]
            )
        ]

        first_position = np.maximum.accumulate(

            np.where(

                new_block,

                positions,

                0
            )
        )

        counts = (

            first_position

            - indptr[edge_entities]
        )

        assert (counts >= 0).all()

        past_counts[edge_rows, j] = counts

        sampled_counts = np.minimum(

            counts,

            MAX_NEIGHBORS
        )

        # 分批构建邻居，减少临时内存占用
        for start in range(

            0,
            len(edge_rows),
            CHUNK_SIZE
        ):

            end = min(

                start + CHUNK_SIZE,

                len(edge_rows)
            )

            rows = edge_rows[start:end]

            history_end = first_position[
                start:end
            ]

            count = sampled_counts[
                start:end
            ]

            indices = (

                history_end[:, None]

                - offsets[None, :]
            )

            valid = (

                offsets[None, :]

                <= count[:, None]
            )

            block = np.full(

                (len(rows), MAX_NEIGHBORS),

                -1,

                dtype="int32"
            )

            block[valid] = edge_rows[
                indices[valid]
            ]

            # --------------------------------------
            # 严格检查全部采样邻居的合法性
            # --------------------------------------

            current_rows = np.broadcast_to(

                rows[:, None],

                block.shape
            )

            actual_neighbors = block[valid]

            actual_current = current_rows[
                valid
            ]

            # 不能使用当前交易或未来交易
            assert np.all(

                times[actual_neighbors]

                < times[actual_current]
            )

            # 必须属于同一个关系实体
            assert np.all(

                entity_ids[actual_neighbors]

                == entity_ids[actual_current]
            )

            # 训练交易不能访问验证集交易
            current_is_train = train_mask[
                actual_current
            ]

            assert np.all(

                train_mask[

                    actual_neighbors[
                        current_is_train
                    ]
                ]
            )

            neighbors[rows, j, :] = block

        report.append({

            "relation": relation,

            "train_history_coverage": float(

                (
                    past_counts[train_mask, j] > 0
                ).mean()
            ),

            "val_history_coverage": float(

                (
                    past_counts[~train_mask, j] > 0
                ).mean()
            ),

            "mean_sampled_neighbors": float(

                np.minimum(

                    past_counts[:, j],

                    MAX_NEIGHBORS

                ).mean()
            )
        })

        print("邻居时间检查通过")

    # 检查真实案例
    example = np.flatnonzero(

        graph["transaction_ids"] == 3341327
    )

    assert len(example) == 1

    example_neighbors = neighbors[
        example[0]
    ]

    example_counts = (

        example_neighbors >= 0

    ).sum(axis=1)

    print("=" * 60)

    print("真实案例3341327邻居复核：")

    print(

        dict(

            zip(

                relations,

                example_counts.tolist()
            )
        )
    )

    assert example_counts.sum() == 81

    unique_count = len(

        np.unique(

            example_neighbors[
                example_neighbors >= 0
            ]
        )
    )

    assert unique_count == 78

    print("真实案例检查通过")

    neighbors.flush()

    print("邻居张量维度：", neighbors.shape)

    del neighbors

    np.save(

        BASE_DIR / "gnn_past_counts.npy",

        past_counts
    )

    pd.DataFrame(report).to_csv(

        BASE_DIR / "gnn_neighbor_tensor_report.csv",

        index=False
    )

    return relations


# ==================================================
# 7. 定义PyTorch Dataset
# ==================================================

class TransactionDataset(Dataset):

    def __init__(
        self,
        split="train",
        with_neighbors=True
    ):

        if split not in ["train", "val"]:

            raise ValueError(
                "split必须为train或者val"
            )

        self.x_num = np.load(

            BASE_DIR / "gnn_x_num.npy",

            mmap_mode="r"
        )

        self.x_cat = np.load(

            BASE_DIR / "gnn_x_cat.npy",

            mmap_mode="r"
        )

        self.labels = np.load(

            BASE_DIR / "gnn_node_labels.npy",

            mmap_mode="r"
        )

        split_array = np.load(

            BASE_DIR / "gnn_node_split.npy"
        )

        split_id = 0 if split == "train" else 1

        self.rows = np.flatnonzero(

            split_array == split_id
        )

        self.with_neighbors = with_neighbors

        if with_neighbors:

            self.neighbors = np.load(

                BASE_DIR / "gnn_neighbors.npy",

                mmap_mode="r"
            )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = int(self.rows[index])

        sample = {

            "node_id": row,

            "x_num": torch.tensor(

                self.x_num[row].copy(),

                dtype=torch.float32
            ),

            "x_cat": torch.tensor(

                self.x_cat[row].copy(),

                dtype=torch.long
            ),

            "label": torch.tensor(

                float(self.labels[row]),

                dtype=torch.float32
            )
        }

        if self.with_neighbors:

            neighbor_ids = torch.tensor(

                self.neighbors[row].copy(),

                dtype=torch.long
            )

            sample["neighbor_ids"] = neighbor_ids

            sample["neighbor_mask"] = (

                neighbor_ids >= 0
            )

        return sample


# ==================================================
# 8. 定义类别Embedding编码器
# ==================================================

class CategoricalEncoder(nn.Module):

    def __init__(
        self,
        cardinalities,
        embedding_dim=8
    ):

        super().__init__()

        self.embeddings = nn.ModuleList([

            nn.Embedding(

                num_embeddings=cardinality,

                embedding_dim=embedding_dim
            )

            for cardinality in cardinalities
        ])

    def forward(self, x_cat):

        outputs = []

        for j, embedding in enumerate(
            self.embeddings
        ):

            output = embedding(

                x_cat[:, j]
            )

            outputs.append(output)

        return torch.cat(

            outputs,

            dim=1
        )


# ==================================================
# 9. 验证Dataset、DataLoader和Embedding
# ==================================================

def check_pytorch_pipeline(metadata):

    torch.manual_seed(42)

    train_dataset = TransactionDataset(

        split="train",

        with_neighbors=True
    )

    val_dataset = TransactionDataset(

        split="val",

        with_neighbors=True
    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=256,

        shuffle=False,

        num_workers=0
    )

    batch = next(iter(train_loader))

    print("=" * 70)
    print("PyTorch数据管道验证")
    print("=" * 70)

    print("训练集Dataset数量：", len(train_dataset))

    print("验证集Dataset数量：", len(val_dataset))

    for key, value in batch.items():

        print(

            key,

            "维度：",

            tuple(value.shape),

            "类型：",

            value.dtype
        )

    cardinalities = [

        item["cardinality"]

        for item in metadata["categorical"]
    ]

    encoder = CategoricalEncoder(

        cardinalities,

        embedding_dim=EMBEDDING_DIM
    )

    # 本节只检查前向传播，不训练参数
    with torch.no_grad():

        categorical_embedding = encoder(

            batch["x_cat"]
        )

        transaction_input = torch.cat(

            [

                batch["x_num"],

                categorical_embedding
            ],

            dim=1
        )

    assert torch.isfinite(
        transaction_input
    ).all()

    assert categorical_embedding.shape[1] == (

        len(cardinalities) * EMBEDDING_DIM
    )

    assert batch["neighbor_ids"].shape == (

        256,

        len(metadata["relations"]),

        MAX_NEIGHBORS
    )

    assert torch.equal(

        batch["neighbor_mask"],

        batch["neighbor_ids"] >= 0
    )

    # 检查Embedding参数数量
    parameter_count = sum(

        p.numel()

        for p in encoder.parameters()
    )

    print("=" * 60)

    print("类别Embedding维度：",

          tuple(categorical_embedding.shape))

    print("拼接后交易输入维度：",

          tuple(transaction_input.shape))

    print("Embedding参数数量：",

          parameter_count)

    print("PyTorch前向传播检查通过")

    return int(transaction_input.shape[1])


# ==================================================
# 10. 主程序
# ==================================================

def main():

    start = time.time()

    print("PyTorch版本：", torch.__version__)

    print("CUDA是否可用：", torch.cuda.is_available())

    with np.load(

        BASE_DIR / "gnn_temporal_graph.npz",

        allow_pickle=False

    ) as graph:

        (
            X,
            labels,
            split,
            numeric_cols,
            categorical_cols

        ) = load_transaction_features(graph)

        train_mask = split == 0

        print("=" * 60)

        print("原始交易特征维度：", X.shape)

        print("原始数值特征数量：", len(numeric_cols))

        print("原始类别特征数量：", len(categorical_cols))

        # 数值特征
        numeric_metadata = encode_numeric_features(

            X,

            numeric_cols,

            train_mask
        )

        # 类别特征
        categorical_metadata = encode_categorical_features(

            X,

            categorical_cols,

            train_mask
        )

        del X

        # 时序邻居
        relations = build_neighbor_tensor(graph)

        # 保存标签、数据划分和真实交易ID
        np.save(

            BASE_DIR / "gnn_node_labels.npy",

            labels
        )

        np.save(

            BASE_DIR / "gnn_node_split.npy",

            split
        )

        np.save(

            BASE_DIR / "gnn_node_transaction_ids.npy",

            graph["transaction_ids"]
        )

    metadata = {

        "numeric": numeric_metadata,

        "categorical": categorical_metadata,

        "relations": relations,

        "max_neighbors": MAX_NEIGHBORS,

        "embedding_dim": EMBEDDING_DIM,

        "min_category_frequency": MIN_CATEGORY_FREQ,

        "original_feature_count": 446,

        "categorical_feature_count": len(
            categorical_cols
        ),

        "categorical_embedding_dim": (

            len(categorical_cols) * EMBEDDING_DIM
        )
    }

    # 验证PyTorch数据管道
    input_dim = check_pytorch_pipeline(
        metadata
    )

    metadata["transaction_input_dim"] = input_dim

    # 保存预处理配置
    with open(

        BASE_DIR / "gnn_preprocess.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            metadata,

            f,

            ensure_ascii=False,

            indent=2
        )

    print("=" * 60)

    print("GNN节点特征与数据管道构建全部完成")

    print("交易节点数量：", len(labels))

    print("训练集交易数量：", (split == 0).sum())

    print("验证集交易数量：", (split == 1).sum())

    print("数值输入维度：",

          numeric_metadata["numeric_dim"])

    print("类别特征数量：", len(categorical_cols))

    print("每个类别Embedding维度：", EMBEDDING_DIM)

    print("最终交易输入维度：", input_dim)

    print("关系类型数量：", len(relations))

    print("每种关系邻居数量上限：", MAX_NEIGHBORS)

    print("标准化参数与类别词表仅使用训练集构建")

    print("全部邻居严格早于当前交易")

    print("欺诈标签独立保存，未参与特征编码")

    print("Dataset与DataLoader验证通过")

    print("Embedding前向传播验证通过")

    print("测试集未参与实验")

    print("原始数据未被修改")

    print("总耗时：", round(time.time() - start, 2), "秒")

    print("=" * 60)


if __name__ == "__main__":

    main()