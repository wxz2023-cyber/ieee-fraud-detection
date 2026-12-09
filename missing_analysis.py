import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def analyze_data(file_name):

    file_path = BASE_DIR / file_name

    total_rows = 0
    missing_counts = None
    data_types = {}

    # 每次读取20000行，降低内存占用
    reader = pd.read_csv(
        file_path,
        chunksize=20000,
        low_memory=False
    )

    for i, chunk in enumerate(reader):

        total_rows += len(chunk)

        # 统计每一列缺失值的数量
        chunk_missing = chunk.isna().sum()

        if missing_counts is None:
            missing_counts = chunk_missing
        else:
            missing_counts += chunk_missing

        # 记录数据类型
        for column, dtype in chunk.dtypes.items():

            if column not in data_types:
                data_types[column] = set()

            data_types[column].add(str(dtype))

        print(
            f"{file_name}："
            f"已读取 {total_rows} 行"
        )

    # 计算缺失率
    missing_rate = missing_counts / total_rows

    result = pd.DataFrame({
        "dtype": [
            " / ".join(sorted(data_types[col]))
            for col in missing_counts.index
        ],
        "missing_count": missing_counts,
        "missing_rate": missing_rate
    })

    result = result.sort_values(
        "missing_rate",
        ascending=False
    )

    print("=" * 60)
    print("文件名称：", file_name)
    print("=" * 60)

    print("数据行数：", total_rows)
    print("数据列数：", len(result))

    print("\n数据类型分布：")
    print(result["dtype"].value_counts())

    print("\n缺失率最高的20个字段：")
    print(result.head(20))

    print("\n缺失值统计：")

    print(
        "没有缺失值的字段数量：",
        (result["missing_rate"] == 0).sum()
    )

    print(
        "存在缺失值的字段数量：",
        (result["missing_rate"] > 0).sum()
    )

    print(
        "缺失率超过50%的字段数量：",
        (result["missing_rate"] > 0.5).sum()
    )

    print(
        "缺失率超过90%的字段数量：",
        (result["missing_rate"] > 0.9).sum()
    )

    print(
        "完全缺失的字段数量：",
        (result["missing_rate"] == 1).sum()
    )

    # 保存分析报告
    output_name = file_name.replace(
        ".csv",
        "_missing_report.csv"
    )

    result.to_csv(
        BASE_DIR / output_name,
        index_label="feature"
    )

    print("\n报告已保存：", output_name)


# 分析交易表
analyze_data("train_transaction.csv")

# 分析身份表
analyze_data("train_identity.csv")