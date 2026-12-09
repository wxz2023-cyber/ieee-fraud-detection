import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

RELATIONS = ["E1", "E4", "E6"]

MAX_HISTORY = 20
CHUNK_SIZE = 8192

AMOUNT_BINS = [
    0, 10, 25, 50, 100,
    250, 500, 1000, np.inf
]


# ==================================================
# 1. 读取已有GNN数据
# ==================================================

def load_data():

    with open(
        BASE_DIR / "gnn_preprocess.json",
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    with np.load(
        BASE_DIR / "gnn_temporal_graph.npz",
        allow_pickle=False
    ) as graph:

        transaction_ids = graph["transaction_ids"]
        times = graph["transaction_times"]
        train_mask = graph["train_mask"]
        val_mask = graph["val_mask"]

        relations = graph["relation_names"].tolist()

        entity_ids = {
            name: graph[f"{name}_entity_ids"]
            for name in RELATIONS
        }

    neighbors = np.load(
        BASE_DIR / "gnn_neighbors.npy",
        mmap_mode="r"
    )

    past_counts = np.load(
        BASE_DIR / "gnn_past_counts.npy",
        mmap_mode="r"
    )

    node_ids = np.load(
        BASE_DIR / "gnn_node_transaction_ids.npy"
    )

    node_split = np.load(
        BASE_DIR / "gnn_node_split.npy"
    )

    n = len(transaction_ids)

    # 数据一致性检查
    assert np.array_equal(transaction_ids, node_ids)

    assert len(np.unique(transaction_ids)) == n

    assert np.array_equal(train_mask, node_split == 0)

    assert np.array_equal(val_mask, node_split == 1)

    assert np.all(train_mask ^ val_mask)

    assert np.all(times[1:] >= times[:-1])

    assert (
        times[train_mask].max()
        < times[val_mask].min()
    )

    assert relations == metadata["relations"]

    assert neighbors.shape == (
        n,
        len(relations),
        metadata["max_neighbors"]
    )

    assert MAX_HISTORY <= neighbors.shape[2]

    assert past_counts.shape == (
        n,
        len(relations)
    )

    assert neighbors.min() >= -1
    assert neighbors.max() < n

    print("=" * 60)
    print("已有GNN数据读取完成")
    print("=" * 60)

    print("交易节点数量：", n)
    print("训练集数量：", train_mask.sum())
    print("验证集数量：", val_mask.sum())
    print("原始图关系：", relations)
    print("本次序列关系：", RELATIONS)
    print("原始邻居张量：", neighbors.shape)
    print("节点及数据划分一致性检查：通过")

    return {
        "metadata": metadata,
        "transaction_ids": transaction_ids,
        "times": times,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "relations": relations,
        "entity_ids": entity_ids,
        "neighbors": neighbors,
        "past_counts": past_counts
    }


# ==================================================
# 2. 将邻居转换为正向时序序列
# ==================================================

def reverse_history(neighbor_block):

    """
    输入：
        [最近交易, 较早交易, 最早交易, -1, -1]

    输出：
        [最早交易, 较早交易, 最近交易, -1, -1]
    """

    valid = neighbor_block >= 0

    lengths = valid.sum(axis=1)

    k = neighbor_block.shape[1]

    positions = np.arange(k)[None, :]

    expected_mask = (
        positions < lengths[:, None]
    )

    # 检查有效邻居是否连续排列
    assert np.array_equal(
        valid,
        expected_mask
    )

    reverse_indices = (
        lengths[:, None]
        - 1
        - positions
    )

    safe_indices = np.clip(
        reverse_indices,
        0,
        k - 1
    )

    ordered = np.take_along_axis(
        neighbor_block,
        safe_indices,
        axis=1
    )

    ordered = np.where(
        expected_mask,
        ordered,
        -1
    ).astype("int32")

    return ordered, lengths


# ==================================================
# 3. 验证序列反转函数
# ==================================================

def check_reverse_history():

    example = np.array([
        [105, 98, 76, -1, -1],
        [33, 21, -1, -1, -1],
        [-1, -1, -1, -1, -1],
        [50, 40, 30, 20, 10]
    ], dtype="int32")

    ordered, lengths = reverse_history(
        example
    )

    expected = np.array([
        [76, 98, 105, -1, -1],
        [21, 33, -1, -1, -1],
        [-1, -1, -1, -1, -1],
        [10, 20, 30, 40, 50]
    ], dtype="int32")

    assert np.array_equal(
        ordered,
        expected
    )

    assert lengths.tolist() == [
        3, 2, 0, 5
    ]

    print("=" * 60)
    print("序列顺序转换测试：通过")
    print("=" * 60)

    print("转换前：")
    print(example)

    print("转换后：")
    print(ordered)

    print("有效序列长度：")
    print(lengths)


# ==================================================
# 4. 构建历史行为序列
# ==================================================

def build_sequences(data):

    times = data["times"]

    train_mask = data["train_mask"]

    neighbors = data["neighbors"]

    past_counts = data["past_counts"]

    n = len(times)
    r = len(RELATIONS)

    sequences = np.lib.format.open_memmap(
        BASE_DIR / "transformer_history_ids.npy",
        mode="w+",
        dtype="int32",
        shape=(n, r, MAX_HISTORY)
    )

    sequences[:] = -1

    lengths = np.zeros(
        (n, r),
        dtype="int16"
    )

    # 没有历史交易时，时间目标保持NaN
    target_log_gap = np.full(
        (n, r),
        np.nan,
        dtype="float32"
    )

    for j, relation in enumerate(RELATIONS):

        relation_index = data["relations"].index(
            relation
        )

        entity = data["entity_ids"][relation]

        print("=" * 60)
        print("正在构建序列：", relation)
        print("=" * 60)

        for start in range(
            0, n, CHUNK_SIZE
        ):

            end = min(
                start + CHUNK_SIZE,
                n
            )

            current_rows = np.arange(
                start, end
            )

            original = neighbors[
                start:end,
                relation_index,
                :MAX_HISTORY
            ]

            # --------------------------------------
            # 4.1 将序列转换为从最早到最近
            # --------------------------------------

            ordered, local_lengths = (
                reverse_history(original)
            )

            valid = ordered >= 0

            expected_lengths = np.minimum(
                past_counts[
                    start:end,
                    relation_index
                ],
                MAX_HISTORY
            )

            assert np.array_equal(
                local_lengths,
                expected_lengths
            )

            current_matrix = np.broadcast_to(
                current_rows[:, None],
                ordered.shape
            )

            history_rows = ordered[valid]

            target_rows = current_matrix[valid]

            # --------------------------------------
            # 4.2 检查是否存在未来信息泄漏
            # --------------------------------------

            assert np.all(
                times[history_rows]
                < times[target_rows]
            )

            # 历史交易必须属于同一代理实体
            assert np.all(
                entity[history_rows]
                == entity[target_rows]
            )

            assert np.all(
                entity[history_rows] >= 0
            )

            # --------------------------------------
            # 4.3 检查序列内部时间顺序
            # --------------------------------------

            safe_ids = np.maximum(
                ordered, 0
            )

            history_times = times[safe_ids]

            adjacent_valid = (
                valid[:, 1:]
                & valid[:, :-1]
            )

            assert np.all(
                (
                    history_times[:, 1:]
                    >= history_times[:, :-1]
                )[adjacent_valid]
            )

            # 训练样本不能使用验证集历史交易
            current_is_train = train_mask[
                target_rows
            ]

            assert np.all(
                train_mask[
                    history_rows[
                        current_is_train
                    ]
                ]
            )

            # --------------------------------------
            # 4.4 保存历史序列
            # --------------------------------------

            sequences[
                start:end, j, :
            ] = ordered

            lengths[
                start:end, j
            ] = local_lengths

            # --------------------------------------
            # 4.5 构建时间间隔预测目标
            # --------------------------------------

            has_history = local_lengths > 0

            local_rows = np.flatnonzero(
                has_history
            )

            last_history = ordered[
                local_rows,
                local_lengths[local_rows] - 1
            ]

            gaps = (
                times[current_rows[local_rows]]
                - times[last_history]
            )

            assert np.all(gaps > 0)

            target_log_gap[
                current_rows[local_rows], j
            ] = np.log1p(gaps).astype(
                "float32"
            )

        print(
            "有效历史覆盖率：",
            round((lengths[:, j] > 0).mean(), 6)
        )

        print(
            "平均序列长度：",
            round(lengths[:, j].mean(), 6)
        )

        print("时间顺序及代理实体检查：通过")

    sequences.flush()

    np.save(
        BASE_DIR / "transformer_history_lengths.npy",
        lengths
    )

    np.save(
        BASE_DIR / "transformer_target_log_gap.npy",
        target_log_gap
    )

    assert np.array_equal(
        np.isfinite(target_log_gap),
        lengths > 0
    )

    print("=" * 60)

    print("历史序列张量维度：", sequences.shape)

    print("序列长度张量维度：", lengths.shape)

    print("时间预测目标维度：", target_log_gap.shape)

    return sequences, lengths, target_log_gap


# ==================================================
# 5. 构建交易金额与类别预测目标
# ==================================================

def build_targets(data):

    # 不读取欺诈标签
    columns = [
        "TransactionID",
        "TransactionAmt",
        "ProductCD"
    ]

    train = pd.read_parquet(
        BASE_DIR / "train_split.parquet",
        columns=columns
    )

    val = pd.read_parquet(
        BASE_DIR / "val_split.parquet",
        columns=columns
    )

    raw = pd.concat(
        [train, val],
        ignore_index=True
    ).set_index("TransactionID")

    assert raw.index.is_unique

    ids = data["transaction_ids"]

    assert len(raw) == len(ids)

    assert raw.index.difference(
        pd.Index(ids)
    ).empty

    raw = raw.loc[ids]

    # ----------------------------------------------
    # 5.1 金额区间Token
    # ----------------------------------------------

    amount = raw["TransactionAmt"].to_numpy(
        dtype="float64",
        copy=True
    )

    assert np.isfinite(amount).all()

    assert (amount >= 0).all()

    boundaries = np.array(
        AMOUNT_BINS[1:-1]
    )

    amount_tokens = np.searchsorted(
        boundaries,
        amount,
        side="right"
    ).astype("int64")

    assert amount_tokens.min() >= 0

    assert amount_tokens.max() < 8

    # 保存连续金额信息
    log_amount = np.log1p(
        amount
    ).astype("float32")

    # ----------------------------------------------
    # 5.2 获取ProductCD类别编码
    # ----------------------------------------------

    categorical_metadata = data[
        "metadata"
    ]["categorical"]

    categorical_names = [
        item["feature"]
        for item in categorical_metadata
    ]

    product_index = categorical_names.index(
        "ProductCD"
    )

    product_meta = categorical_metadata[
        product_index
    ]

    x_cat = np.load(
        BASE_DIR / "gnn_x_cat.npy",
        mmap_mode="r"
    )

    assert len(x_cat) == len(ids)

    product_tokens = np.array(
        x_cat[:, product_index],
        dtype="int64",
        copy=True
    )

    cardinality = product_meta["cardinality"]

    assert product_tokens.min() >= 0

    assert product_tokens.max() < cardinality

    # ----------------------------------------------
    # 5.3 修复后的类别编码一致性验证
    # ----------------------------------------------

    product_values = raw[
        "ProductCD"
    ].astype("string")

    mapped = product_values.map(
        product_meta["vocabulary"]
    )

    mapped_codes = mapped.fillna(1).to_numpy(
        dtype="int64",
        copy=True
    )

    missing_mask = product_values.isna().to_numpy(
        dtype=bool,
        copy=True
    )

    # 使用np.where创建新数组
    # 避免修改Pandas返回的只读数组
    expected = np.where(
        missing_mask,
        0,
        mapped_codes
    ).astype("int64")

    assert np.array_equal(
        product_tokens,
        expected
    ), "ProductCD类别编码不一致"

    print("ProductCD类别编码一致性检查：通过")

    # ----------------------------------------------
    # 5.4 保存自监督预测目标
    # ----------------------------------------------

    np.save(
        BASE_DIR / "transformer_target_amount_bin.npy",
        amount_tokens
    )

    np.save(
        BASE_DIR / "transformer_target_log_amount.npy",
        log_amount
    )

    np.save(
        BASE_DIR / "transformer_target_product.npy",
        product_tokens
    )

    print("=" * 60)
    print("自监督预测目标构建完成")
    print("=" * 60)

    print("金额区间类别数：", 8)

    print("ProductCD词表大小：", cardinality)

    print("金额区间目标维度：", amount_tokens.shape)

    print("商品类别目标维度：", product_tokens.shape)

    print("连续金额目标维度：", log_amount.shape)

    print("类别编码一致性检查：通过")

    return (
        amount_tokens,
        product_tokens,
        product_meta
    )


# ==================================================
# 6. 分析不同代理实体序列长度
# ==================================================

def analyze_sequences(data, lengths):

    results = []

    for split_name, mask in [
        ("train", data["train_mask"]),
        ("val", data["val_mask"])
    ]:

        for j, relation in enumerate(RELATIONS):

            values = lengths[mask, j]

            result = {

                "split": split_name,

                "relation": relation,

                "transaction_count": len(values),

                "history_coverage": (
                    values > 0
                ).mean(),

                "mean_length": values.mean(),

                "median_length": np.median(values),

                "empty_rate": (
                    values == 0
                ).mean(),

                "length_1_4_rate": (
                    (values >= 1)
                    & (values <= 4)
                ).mean(),

                "length_5_9_rate": (
                    (values >= 5)
                    & (values <= 9)
                ).mean(),

                "length_10_19_rate": (
                    (values >= 10)
                    & (values <= 19)
                ).mean(),

                "full_length_rate": (
                    values == MAX_HISTORY
                ).mean()
            }

            results.append(result)

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "transformer_sequence_report.csv",
        index=False
    )

    print("=" * 120)

    print("各代理实体交易序列长度统计")

    print("=" * 120)

    print(
        report.round(6).to_string(index=False)
    )

    return report


# ==================================================
# 7. 分析自监督预测目标分布
# ==================================================

def analyze_targets(
    data,
    amount_tokens,
    product_tokens,
    product_meta
):

    results = []

    for split_name, mask in [
        ("train", data["train_mask"]),
        ("val", data["val_mask"])
    ]:

        for target_name, tokens, size in [

            ("amount_bin", amount_tokens, 8),

            (
                "ProductCD",
                product_tokens,
                product_meta["cardinality"]
            )
        ]:

            counts = np.bincount(
                tokens[mask],
                minlength=size
            )

            for token, count in enumerate(counts):

                results.append({

                    "split": split_name,

                    "target": target_name,

                    "token": token,

                    "count": int(count),

                    "ratio": count / mask.sum()
                })

    report = pd.DataFrame(results)

    report.to_csv(
        BASE_DIR / "transformer_target_report.csv",
        index=False
    )

    print("=" * 80)

    print("自监督预测目标分布")

    print("=" * 80)

    print(
        report.round(6).to_string(index=False)
    )


# ==================================================
# 8. 验证真实冷启动交易序列
# ==================================================

def show_example(
    data,
    sequences,
    lengths,
    amount_tokens,
    product_tokens,
    target_log_gap
):

    ids = data["transaction_ids"]

    times = data["times"]

    positions = np.flatnonzero(
        ids == 3341327
    )

    assert len(positions) == 1

    row = positions[0]

    print("=" * 70)

    print("真实交易序列演示")

    print("=" * 70)

    print("当前交易ID：", ids[row])

    print("当前交易时间：", times[row])

    for j, relation in enumerate(RELATIONS):

        length = int(lengths[row, j])

        history = sequences[
            row, j, :length
        ]

        print("-" * 60)

        print("关系：", relation)

        print("有效历史长度：", length)

        print(
            "历史交易ID：",
            ids[history].tolist()
        )

        print(
            "历史交易时间：",
            times[history].tolist()
        )

        print(
            "历史金额Token：",
            amount_tokens[history].tolist()
        )

        print(
            "历史ProductCD Token：",
            product_tokens[history].tolist()
        )

        print(
            "当前交易金额预测目标：",
            amount_tokens[row]
        )

        print(
            "当前交易类别预测目标：",
            product_tokens[row]
        )

        print(
            "当前交易时间预测目标：",
            target_log_gap[row, j]
        )

    assert lengths[row].tolist() == [
        20, 1, 0
    ]

    print("真实冷启动交易序列复核：通过")


# ==================================================
# 9. 保存序列模型配置
# ==================================================

def save_metadata(data, product_meta):

    metadata = {

        "relations": RELATIONS,

        "max_history": MAX_HISTORY,

        "sequence_order": "oldest_to_newest",

        "padding_side": "right",

        "padding_id": -1,

        "amount_class_count": 8,

        "amount_bins": [
            0, 10, 25, 50, 100,
            250, 500, 1000, None
        ],

        "product_cardinality": (
            product_meta["cardinality"]
        ),

        "product_vocabulary": (
            product_meta["vocabulary"]
        ),

        "numeric_dim": (
            data["metadata"]["numeric"]["numeric_dim"]
        ),

        "categorical_count": (
            data["metadata"]["categorical_feature_count"]
        ),

        "time_target": "log1p_gap_seconds",

        "missing_time_target": "NaN",

        "includes_current_transaction": False,

        "history_contains_fraud_labels": False,

        "test_included": False
    }

    with open(
        BASE_DIR / "transformer_sequence_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print("Transformer序列配置保存完成")


# ==================================================
# 10. 主程序
# ==================================================

def main():

    start = time.time()

    # 检查序列反转算法
    check_reverse_history()

    # 读取已有图结构和历史邻居
    data = load_data()

    # 构建历史序列
    sequences, lengths, target_log_gap = (
        build_sequences(data)
    )

    # 构建自监督预测目标
    amount_tokens, product_tokens, product_meta = (
        build_targets(data)
    )

    # 分析序列分布
    analyze_sequences(
        data,
        lengths
    )

    # 分析预测目标分布
    analyze_targets(
        data,
        amount_tokens,
        product_tokens,
        product_meta
    )

    # 真实交易验证
    show_example(
        data,
        sequences,
        lengths,
        amount_tokens,
        product_tokens,
        target_log_gap
    )

    # 保存配置
    save_metadata(
        data,
        product_meta
    )

    print("=" * 70)

    print("Transformer交易行为序列构建全部完成")

    print("=" * 70)

    print(
        "交易节点数量：",
        len(data["transaction_ids"])
    )

    print(
        "历史序列张量维度：",
        sequences.shape
    )

    print(
        "代理实体关系数量：",
        len(RELATIONS)
    )

    print(
        "每种关系最大历史长度：",
        MAX_HISTORY
    )

    print("金额区间类别数：", 8)

    print(
        "ProductCD类别数：",
        product_meta["cardinality"]
    )

    print("全部序列按时间正向排列")

    print("当前交易未进入自身历史序列")

    print("所有历史交易严格早于当前交易")

    print("训练序列未使用验证集交易")

    print("类别编码一致性检查通过")

    print("欺诈标签未参与序列构建")

    print("测试集未参与实验")

    print("没有训练任何模型")

    print("原始数据未被修改")

    print(
        "总耗时：",
        round(time.time() - start, 2),
        "秒"
    )

    print("全部序列文件已保存")

    print("=" * 70)


if __name__ == "__main__":

    main()