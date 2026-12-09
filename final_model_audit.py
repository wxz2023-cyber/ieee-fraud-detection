import ast
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent


# 1. 计算文件指纹，防止后续模型被意外修改
def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


# 2. 检查最终候选配置及历史预测
def audit_config():
    config = json.loads(
        (BASE / "final_candidate_config.json").read_text()
    )

    assert config["candidate"] == "SOFT_BEST"
    assert config["status"] == "candidate_frozen"
    assert config["components"] == {"LGB": 0.6, "CAT_D": 0.4}
    assert config["test_used"] is False

    threshold = config["threshold"]

    assert np.isclose(
        threshold, 0.1434815000723551,
        atol=1e-10, rtol=0
    )

    df = pd.read_parquet(
        BASE / "final_candidate_val_scores.parquet"
    )

    assert len(df) == 118108
    assert df.index.is_unique

    score = 0.6 * df["LGB"] + 0.4 * df["CAT_D"]

    assert np.allclose(
        score, df["SOFT_BEST"],
        atol=1e-8, rtol=1e-6
    )

    pred = df["SOFT_BEST"] >= threshold

    assert np.array_equal(pred, df["final_alert"])

    print("\n候选模型配置：")
    print(json.dumps(config, indent=2, ensure_ascii=False))

    expected = {
        "development": (1533, 565, 1017, 55939),
        "check": (1135, 496, 926, 56497)
    }

    for split, counts in expected.items():
        mask = df["fusion_split"] == split
        y = df.loc[mask, "isFraud"].to_numpy()
        p = pred[mask].to_numpy()

        assert mask.sum() == 59054

        tp = int(((y == 1) & p).sum())
        fp = int(((y == 0) & p).sum())
        fn = int(((y == 1) & ~p).sum())
        tn = int(((y == 0) & ~p).sum())

        assert (tp, fp, fn, tn) == counts

        print(split, "TP:", tp, "FP:", fp,
              "FN:", fn, "TN:", tn)

    print("历史评分与分类配置一致性：通过")

    return config


# 3. 检查LightGBM模型
def audit_lightgbm():
    path = BASE / "lightgbm_V10_V9A_T2_model.txt"

    assert path.exists(), f"未找到模型：{path.name}"

    model = lgb.Booster(model_file=str(path))
    features = model.feature_name()

    assert len(features) == 446
    assert len(set(features)) == 446

    result = {
        "filename": path.name,
        "sha256": sha256_file(path),
        "feature_count": len(features),
        "tree_count": model.num_trees(),
        "features": features
    }

    print("\nLightGBM模型检查：")
    print("模型文件：", path.name)
    print("特征数量：", len(features))
    print("决策树数量：", model.num_trees())
    print("后20个特征：", features[-20:])
    print("SHA256：", result["sha256"])

    return result


# 4. 查找并检查CatBoost候选文件
def audit_catboost(lgb_info):
    candidates = []

    paths = sorted(BASE.glob("*.cbm"))

    # 兼容使用.model或.bin后缀保存的CatBoost模型
    for path in BASE.iterdir():
        if (
            path.is_file()
            and "cat" in path.name.lower()
            and path.suffix.lower() in [".model", ".bin"]
        ):
            paths.append(path)

    for path in sorted(set(paths)):
        model = CatBoostClassifier()

        try:
            model.load_model(str(path))
        except Exception as e:
            print("模型读取失败：", path.name, str(e))
            continue

        features = list(model.feature_names_)

        # 最终CAT_D为446维特征
        if len(features) != 446:
            continue

        cat_indices = model.get_cat_feature_indices()

        info = {
            "filename": path.name,
            "sha256": sha256_file(path),
            "feature_count": len(features),
            "tree_count": int(model.tree_count_),
            "features": features,
            "categorical_features": [
                features[i] for i in cat_indices
            ],
            "same_feature_set": (
                set(features) == set(lgb_info["features"])
            ),
            "same_feature_order": (
                features == lgb_info["features"]
            )
        }

        candidates.append(info)

        print("\nCatBoost候选模型：")
        print("文件：", path.name)
        print("特征数量：", len(features))
        print("决策树数量：", model.tree_count_)
        print("类别特征数量：", len(cat_indices))
        print("与LightGBM特征集合一致：",
              info["same_feature_set"])
        print("与LightGBM特征顺序一致：",
              info["same_feature_order"])
        print("类别特征：", info["categorical_features"])
        print("SHA256：", info["sha256"])

    if not candidates:
        print("警告：当前目录未发现446维CatBoost模型")

    return candidates


# 5. 检查已有历史特征文件
def audit_history():
    results = []

    for filename in [
        "v9_train_history_features.parquet",
        "v9_val_history_features.parquet"
    ]:
        path = BASE / filename
        assert path.exists(), filename

        parquet = pq.ParquetFile(path)
        columns = parquet.schema_arrow.names

        e1_columns = [
            c for c in columns if c.startswith("E1_")
        ]

        assert len(e1_columns) == 8

        info = {
            "filename": filename,
            "rows": parquet.metadata.num_rows,
            "E1_features": e1_columns
        }

        results.append(info)

        print("\n历史特征文件：", filename)
        print("样本数量：", info["rows"])
        print("E1特征：", e1_columns)

    return results


# 6. 查找原始特征工程和训练脚本
def audit_source_code():
    sources = []

    for path in sorted(BASE.glob("*.py")):
        name = path.name.lower()

        if not any(
            token in name for token in [
                "lightgbm", "catboost", "v9", "v10", "voting"
            ]
        ):
            continue

        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeError):
            continue

        functions = [
            {
                "name": node.name,
                "line": node.lineno
            }
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        sources.append({
            "filename": path.name,
            "sha256": sha256_file(path),
            "functions": functions
        })

        print("\n源码文件：", path.name)

        for item in functions:
            print(f"  第{item['line']}行：{item['name']}")

    return sources


# 7. 主程序
def main():
    config = audit_config()
    lgb_info = audit_lightgbm()
    cat_candidates = audit_catboost(lgb_info)
    history = audit_history()
    sources = audit_source_code()

    manifest = {
        "config": config,
        "lightgbm": lgb_info,
        "catboost_candidates": cat_candidates,
        "history_features": history,
        "source_files": sources,
        "validation_inference_replayed": False,
        "test_used": False,
        "status": "asset_audit_completed"
    }

    path = BASE / "final_model_asset_manifest.json"

    path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("最终模型资产审计完成")
    print("CatBoost候选文件数量：", len(cat_candidates))
    print("未重新训练任何模型")
    print("未读取独立测试集")
    print("模型实际推理复现：待完成")
    print("资产清单：", path.name)


if __name__ == "__main__":
    main()