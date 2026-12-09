import ast
import json
import time
import hashlib
import __future__
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "lightgbm_baseline_v9.py"

RAW_COLUMNS = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "card1"
]

HISTORY_COLUMNS = [
    "E1_entity_valid",
    "E1_hist_count",
    "E1_last_gap",
    "E1_count_1h",
    "E1_count_24h",
    "E1_amt_mean",
    "E1_amt_std",
    "E1_amt_ratio"
]

ATOL = 1e-7
RTOL = 1e-7


# 1. 文件数字指纹
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# 2. 提取原始V9函数，不执行旧脚本的训练代码
def load_history_functions():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))

    namespace = {
        "np": np,
        "pd": pd,
        "numpy": np,
        "pandas": pd,
        "time": time,
        "Path": Path,
        "BASE_DIR": BASE
    }

    # 加载原脚本中的字面量常量
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue

            for target in node.targets:
                if isinstance(target, ast.Name):
                    namespace[target.id] = value

    # 在同一个命名空间中加载原函数
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
    ]

    module = ast.Module(body=functions, type_ignores=[])

    exec(
        compile(
            module,
            str(SOURCE),
            "exec",
            flags=__future__.annotations.compiler_flag
        ),
        namespace
    )

    build_entity = namespace["build_entity"]
    build_history = namespace["build_history_features"]

    print("原始V9历史特征函数加载完成")

    return build_entity, build_history


# 3. 生成E1历史特征
def generate_history(raw, build_entity, build_history):
    raw = raw.reset_index(drop=True).copy()

    entity = build_entity(raw, ["card1"])
    features = build_history(raw, entity, "E1")

    assert len(features) == len(raw)
    assert features.index.equals(raw.index)
    assert set(HISTORY_COLUMNS).issubset(features.columns)

    output = features[HISTORY_COLUMNS].copy()
    output["TransactionID"] = raw["TransactionID"]

    output = output.set_index("TransactionID")
    assert output.index.is_unique

    return output


# 4. 逐特征比较
def compare_features(name, actual, expected):
    assert actual.index.is_unique
    assert expected.index.is_unique
    assert len(actual) == len(expected)
    assert actual.index.difference(expected.index).empty

    expected = expected.loc[actual.index]

    rows = []

    for col in HISTORY_COLUMNS:
        a = actual[col].to_numpy(dtype=np.float64)
        b = expected[col].to_numpy(dtype=np.float64)

        same = np.isclose(
            a, b,
            atol=ATOL,
            rtol=RTOL,
            equal_nan=True
        )

        exact = (a == b) | (np.isnan(a) & np.isnan(b))
        finite = np.isfinite(a) & np.isfinite(b)

        max_gap = (
            float(np.abs(a[finite] - b[finite]).max())
            if finite.any() else 0.0
        )

        rows.append({
            "experiment": name,
            "feature": col,
            "count": len(a),
            "max_gap": max_gap,
            "exact_mismatch_count": int((~exact).sum()),
            "mismatch_count": int((~same).sum())
        })

    report = pd.DataFrame(rows)

    print("\n一致性检查：", name)
    print(report.to_string(index=False))

    assert report["mismatch_count"].sum() == 0, (
        f"{name}特征复现失败"
    )

    print(name, "：通过")

    return report


# 5. 小样本时间泄漏检查
def check_toy(build_entity, build_history):
    toy = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4, 5],
        "card1": [1, 1, 1, 1, 2],
        "TransactionDT": [100, 200, 200, 300, 400],
        "TransactionAmt": [10, 20, 30, 40, 50]
    })

    history = generate_history(
        toy, build_entity, build_history
    )

    expected_counts = [0, 1, 1, 3, 0]

    assert np.array_equal(
        history["E1_hist_count"].to_numpy(),
        expected_counts
    )

    assert history.loc[2, "E1_amt_mean"] == 10
    assert history.loc[3, "E1_amt_mean"] == 10

    print("\n小样本历史特征：")
    print(history.to_string())
    print("相同时间戳检查：通过")

    # 追加一笔未来交易
    future = pd.DataFrame({
        "TransactionID": [6],
        "card1": [1],
        "TransactionDT": [500],
        "TransactionAmt": [9999]
    })

    extended = pd.concat(
        [toy, future], ignore_index=True
    )

    extended_history = generate_history(
        extended, build_entity, build_history
    )

    return compare_features(
        "未来交易追加检查",
        extended_history.loc[history.index],
        history
    )


# 6. 读取原始数据，不读取欺诈标签
def load_raw(filename):
    raw = pd.read_parquet(
        BASE / filename,
        columns=RAW_COLUMNS
    )

    assert raw["TransactionID"].is_unique
    assert raw["TransactionDT"].notna().all()

    return raw.reset_index(drop=True)


# 7. 读取历史保存特征
def load_saved_history(filename):
    history = pd.read_parquet(BASE / filename)

    if "TransactionID" in history.columns:
        history = history.set_index("TransactionID")

    assert history.index.is_unique

    return history[HISTORY_COLUMNS]


# 8. 主程序
def main():
    start = time.time()

    replay_manifest = json.loads(
        (BASE / "final_model_replay_manifest.json").read_text()
    )

    assert replay_manifest["validation_inference_replayed"]
    assert replay_manifest["test_used"] is False

    # 核对此前冻结的模型及特征文件
    for filename, expected_hash in replay_manifest["assets"].items():
        assert sha256_file(BASE / filename) == expected_hash, filename

    print("已冻结模型资产指纹检查：通过")

    build_entity, build_history = load_history_functions()

    reports = [
        check_toy(build_entity, build_history)
    ]

    train = load_raw("train_split.parquet")
    val = load_raw("val_split.parquet")

    assert len(train) == 354324
    assert len(val) == 118108

    assert train["TransactionDT"].max() < val["TransactionDT"].min()

    combined = pd.concat(
        [train, val], ignore_index=True
    )

    assert combined["TransactionID"].is_unique

    print("\n训练集数量：", len(train))
    print("验证集数量：", len(val))
    print("历史交易总量：", len(combined))
    print("训练集与验证集时间隔离：通过")

    # 重新生成训练集和验证集历史特征
    regenerated = generate_history(
        combined, build_entity, build_history
    )

    train_history = regenerated.loc[
        train["TransactionID"]
    ]

    val_history = regenerated.loc[
        val["TransactionID"]
    ]

    saved_train = load_saved_history(
        "v9_train_history_features.parquet"
    )

    saved_val = load_saved_history(
        "v9_val_history_features.parquet"
    )

    reports.append(compare_features(
        "训练集历史特征复现",
        train_history,
        saved_train
    ))

    reports.append(compare_features(
        "验证集历史特征复现",
        val_history,
        saved_val
    ))

    # 单独生成训练集特征
    train_only = generate_history(
        train, build_entity, build_history
    )

    reports.append(compare_features(
        "训练集前缀不变性",
        train_only,
        train_history
    ))

    report = pd.concat(reports, ignore_index=True)

    report.to_csv(
        BASE / "final_history_replay_check.csv",
        index=False
    )

    # 保存新生成的历史特征，不覆盖原始文件
    train_history.to_parquet(
        BASE / "final_replayed_train_history.parquet"
    )

    val_history.to_parquet(
        BASE / "final_replayed_val_history.parquet"
    )

    manifest = {
        "history_source": SOURCE.name,
        "entity_fields": ["card1"],
        "history_features": HISTORY_COLUMNS,
        "train_count": len(train),
        "val_count": len(val),
        "absolute_tolerance": ATOL,
        "relative_tolerance": RTOL,
        "mismatch_count": int(report["mismatch_count"].sum()),
        "exact_mismatch_count": int(
            report["exact_mismatch_count"].sum()
        ),
        "same_timestamp_check": True,
        "future_append_check": True,
        "train_prefix_check": True,
        "history_replayed": True,
        "test_used": False,
        "assets": {
            filename: sha256_file(BASE / filename)
            for filename in [
                SOURCE.name,
                "final_history_replay.py",
                "final_model_replay_manifest.json",
                "train_split.parquet",
                "val_split.parquet",
                "final_replayed_train_history.parquet",
                "final_replayed_val_history.parquet"
            ]
        }
    }

    (BASE / "final_history_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("E1历史特征生成流程复现完成")
    print("复现交易数量：", len(combined))
    print("每笔历史特征数量：", len(HISTORY_COLUMNS))
    print("超出容差的特征数量：", report["mismatch_count"].sum())
    print("非完全相等的特征数量：", report["exact_mismatch_count"].sum())
    print("相同时间戳检查：通过")
    print("未来交易追加检查：通过")
    print("训练集前缀不变性：通过")
    print("未读取欺诈标签")
    print("未读取独立测试集")
    print("未重新训练任何模型")
    print("总耗时：", round(time.time() - start, 2), "秒")
    print("全部结果保存完成")


if __name__ == "__main__":
    main()