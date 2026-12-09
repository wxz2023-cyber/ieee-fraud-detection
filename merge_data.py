import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ==================================================
# 1. 定义文件路径
# ==================================================

transaction_path = BASE_DIR / "train_transaction.csv"
identity_path = BASE_DIR / "train_identity.csv"

output_path = BASE_DIR / "train_merged.parquet"
temp_path = BASE_DIR / "train_merged.tmp"

CHUNK_SIZE = 20000

# ==================================================
# 2. 读取之前的数据类型分析报告
# ==================================================

def get_dtypes(report_name):

    report = pd.read_csv(
        BASE_DIR / report_name,
        index_col="feature"
    )

    dtypes = report["dtype"].replace({
        "str": "string",
        "object": "string"
    }).to_dict()

    return dtypes


transaction_dtypes = get_dtypes(
    "train_transaction_missing_report.csv"
)

identity_dtypes = get_dtypes(
    "train_identity_missing_report.csv"
)

# ==================================================
# 3. 读取身份表
# ==================================================

print("正在读取身份表...")

identity = pd.read_csv(
    identity_path,
    dtype=identity_dtypes
)

print("身份表维度：", identity.shape)

# ==================================================
# 4. 初始化统计变量
# ==================================================

total_rows = 0
matched_rows = 0
fraud_count = 0

writer = None

# ==================================================
# 5. 分块读取交易数据
# ==================================================

reader = pd.read_csv(
    transaction_path,
    dtype=transaction_dtypes,
    chunksize=CHUNK_SIZE
)

print("开始分块合并数据...")

try:

    for i, transaction in enumerate(reader):

        # 进行左连接
        merged = transaction.merge(
            identity,
            on="TransactionID",
            how="left",
            validate="one_to_one",
            indicator=True
        )

        # 检查合并前后行数是否一致
        assert len(merged) == len(transaction)

        # 统计成功匹配身份信息的数量
        matched_rows += (
            merged["_merge"] == "both"
        ).sum()

        # 统计交易数量和欺诈数量
        total_rows += len(merged)
        fraud_count += merged["isFraud"].sum()

        # 删除用于检查合并状态的临时字段
        merged = merged.drop(columns=["_merge"])

        # 转换为 Arrow 数据表
        table = pa.Table.from_pandas(
            merged,
            preserve_index=False
        )

        # 初始化 Parquet 写入器
        if writer is None:

            writer = pq.ParquetWriter(
                temp_path,
                table.schema,
                compression="snappy"
            )

        # 将当前分块写入文件
        writer.write_table(table)

        print(
            f"第 {i + 1} 批合并完成，"
            f"累计处理 {total_rows} 行"
        )

finally:

    if writer is not None:
        writer.close()

# ==================================================
# 6. 保存最终文件
# ==================================================

temp_path.replace(output_path)

# ==================================================
# 7. 验证合并结果
# ==================================================

metadata = pq.ParquetFile(output_path).metadata

print("=" * 60)
print("数据合并结果")
print("=" * 60)

print("合并后行数：", metadata.num_rows)
print("合并后列数：", metadata.num_columns)

print("正常交易数量：", total_rows - fraud_count)
print("欺诈交易数量：", fraud_count)

print(
    "欺诈比例：",
    f"{fraud_count / total_rows:.4%}"
)

print("身份匹配数量：", matched_rows)

print(
    "身份信息覆盖率：",
    f"{matched_rows / total_rows:.2%}"
)

print(
    "文件大小：",
    f"{output_path.stat().st_size / 1024**2:.2f} MB"
)

print("保存路径：", output_path)

print("=" * 60)
print("数据合并完成，原始CSV文件未被修改。")
print("=" * 60)