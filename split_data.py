import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = BASE_DIR / "train_merged.parquet"

# ==================================================
# 1. 读取交易时间
# ==================================================

time_data = pd.read_parquet(
    INPUT_PATH,
    columns=["TransactionDT"]
)

time_data = time_data.sort_values(
    "TransactionDT"
).reset_index(drop=True)

total_rows = len(time_data)

print("总交易数量：", total_rows)

# ==================================================
# 2. 计算时间分界点
# ==================================================

train_index = int(total_rows * 0.6)
val_index = int(total_rows * 0.8)

t1 = int(
    time_data.iloc[train_index]["TransactionDT"]
)

t2 = int(
    time_data.iloc[val_index]["TransactionDT"]
)

assert t1 < t2

print("训练集时间分界点：", t1)
print("验证集时间分界点：", t2)

# ==================================================
# 3. 定义输出文件
# ==================================================

output_paths = {
    "train": BASE_DIR / "train_split.parquet",
    "val": BASE_DIR / "val_split.parquet",
    "test": BASE_DIR / "test_split.parquet"
}

counts = {
    "train": 0,
    "val": 0,
    "test": 0
}

writers = {}

# ==================================================
# 4. 创建 Parquet 读取器
# ==================================================

parquet_file = pq.ParquetFile(INPUT_PATH)

print("=" * 60)
print("开始按照时间划分数据")
print("=" * 60)

# ==================================================
# 5. 分块划分数据
# ==================================================

try:

    for i, batch in enumerate(
        parquet_file.iter_batches(batch_size=20000)
    ):

        time = batch.column(
            batch.schema.get_field_index("TransactionDT")
        )

        # 训练集：时间小于 t1
        train_mask = pc.less(time, t1)

        # 验证集：时间大于等于 t1 且小于 t2
        val_mask = pc.and_(
            pc.greater_equal(time, t1),
            pc.less(time, t2)
        )

        # 测试集：时间大于等于 t2
        test_mask = pc.greater_equal(time, t2)

        # 根据条件筛选当前分块
        subsets = {
            "train": batch.filter(train_mask),
            "val": batch.filter(val_mask),
            "test": batch.filter(test_mask)
        }

        # 分别保存三个数据集
        for name, subset in subsets.items():

            if subset.num_rows == 0:
                continue

            if name not in writers:

                writers[name] = pq.ParquetWriter(
                    output_paths[name],
                    subset.schema,
                    compression="snappy"
                )

            writers[name].write_batch(subset)

            counts[name] += subset.num_rows

        print(
            f"第 {i + 1} 批处理完成，"
            f"累计处理 {sum(counts.values())} 行"
        )

finally:

    for writer in writers.values():
        writer.close()

# ==================================================
# 6. 验证划分结果
# ==================================================

assert sum(counts.values()) == total_rows

print("=" * 60)
print("数据集划分结果")
print("=" * 60)

for name, count in counts.items():

    metadata = pq.ParquetFile(
        output_paths[name]
    ).metadata

    assert metadata.num_rows == count
    assert metadata.num_columns == 434

    print(f"\n数据集：{name}")
    print("交易数量：", count)
    print("字段数量：", metadata.num_columns)
    print(f"样本占比：{count / total_rows:.2%}")

# ==================================================
# 7. 验证时间范围
# ==================================================

time_ranges = {}

for name, path in output_paths.items():

    dt = pd.read_parquet(
        path,
        columns=["TransactionDT"]
    )["TransactionDT"]

    time_ranges[name] = (dt.min(), dt.max())

    print(f"\n{name} 时间范围：")
    print("最小时间：", dt.min())
    print("最大时间：", dt.max())

# 确保时间不存在交叉
assert time_ranges["train"][1] < time_ranges["val"][0]
assert time_ranges["val"][1] < time_ranges["test"][0]

# ==================================================
# 8. 统计训练集标签
# ==================================================

train_labels = pd.read_parquet(
    output_paths["train"],
    columns=["isFraud"]
)["isFraud"]

print("=" * 60)
print("训练集标签分布")
print("=" * 60)

print(train_labels.value_counts())

print(
    "训练集欺诈率：",
    f"{train_labels.mean():.4%}"
)

print("=" * 60)
print("数据集划分成功")
print("三个数据集不存在时间交叉")
print("原始数据未被修改")
print("=" * 60)