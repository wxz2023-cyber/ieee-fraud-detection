import pandas as pd
from pathlib import Path

# 获取当前 Python 文件所在的文件夹
BASE_DIR = Path(__file__).resolve().parent

# 定义数据文件路径
transaction_path = BASE_DIR / "train_transaction.csv"
identity_path = BASE_DIR / "train_identity.csv"

# 读取交易数据的前5行
transaction = pd.read_csv(transaction_path, nrows=5)

# 读取身份数据的前5行
identity = pd.read_csv(identity_path, nrows=5)

# 显示交易数据
print("=" * 60)
print("交易数据")
print("=" * 60)

print(transaction.head())
print("数据维度：", transaction.shape)

# 显示身份数据
print("=" * 60)
print("身份数据")
print("=" * 60)

print(identity.head())
print("数据维度：", identity.shape)