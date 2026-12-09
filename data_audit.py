import pandas as pd
from pathlib import Path

# 1. 获取文件路径
BASE_DIR = Path(__file__).resolve().parent

# 2. 读取需要分析的字段
transaction = pd.read_csv(
    BASE_DIR / "train_transaction.csv",
    usecols=[
        "TransactionID",
        "isFraud",
        "TransactionDT",
        "TransactionAmt"
    ]
)

identity = pd.read_csv(
    BASE_DIR / "train_identity.csv",
    usecols=["TransactionID"]
)

# 3. 统计数据规模
print("=" * 60)
print("一、数据规模")
print("=" * 60)

print("交易记录数量：", len(transaction))
print("身份记录数量：", len(identity))

# 4. 统计标签分布
print("=" * 60)
print("二、标签分布")
print("=" * 60)

label_counts = transaction["isFraud"].value_counts()
label_ratio = transaction["isFraud"].value_counts(
    normalize=True
)

print("各类别样本数量：")
print(label_counts)

print("\n各类别样本比例：")
print(label_ratio)

# 5. 计算正负样本比例
normal_count = label_counts.get(0, 0)
fraud_count = label_counts.get(1, 0)

print("=" * 60)
print("三、样本不平衡程度")
print("=" * 60)

if fraud_count > 0:
    ratio = normal_count / fraud_count
    print(f"正常样本与欺诈样本比例：{ratio:.2f}:1")

# 6. 统计身份信息覆盖率
print("=" * 60)
print("四、身份信息覆盖率")
print("=" * 60)

matched_count = transaction["TransactionID"].isin(
    identity["TransactionID"]
).sum()

coverage = matched_count / len(transaction)

print("具有身份信息的交易数量：", matched_count)
print(f"身份信息覆盖率：{coverage:.2%}")