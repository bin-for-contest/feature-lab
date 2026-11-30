import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


def load_oof_file(folder_path):
    # 폴더 내 oof로 시작하는 csv 파일 자동 탐색 (보통 oof_predictions.csv 또는 oof.csv)
    csv_files = [
        f for f in os.listdir(folder_path)
        if f.endswith(".csv") and "oof" in f.lower()
    ]
    if not csv_files:
        raise FileNotFoundError(f"OOF CSV 파일을 찾을 수 없습니다: {folder_path}")
    return pd.read_csv(os.path.join(folder_path, sorted(csv_files)[0]))


def main():
    parser = argparse.ArgumentParser(
        description="Position-blocked paired bootstrap test across feature subdirectories"
    )
    parser.add_argument(
        "--dir", "-d",
        required=True,
        help="Result directory path (e.g., ./result2-3 or ./result2-5)",
    )
    parser.add_argument(
        "--n_boot", "-b",
        type=int,
        default=10000,
        help="Number of bootstrap resamples (default: 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--out", "-o",
        default=None,
        help="Optional output CSV path (default: <dir>/significance.csv)",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        raise NotADirectoryError(f"디렉토리를 찾을 수 없습니다: {args.dir}")

    # summary.csv가 있으면 그 순서대로, 없으면 하위 폴더 이름순으로 조합 목록 확보
    summary_path = os.path.join(args.dir, "summary.csv")
    if os.path.exists(summary_path):
        feature_sets = pd.read_csv(summary_path)["features"].tolist()
    else:
        feature_sets = sorted(
            d for d in os.listdir(args.dir)
            if os.path.isdir(os.path.join(args.dir, d))
        )

    if "esm" not in feature_sets:
        raise ValueError(f"'esm' 기준 폴더를 찾을 수 없습니다: {feature_sets}")

    base_df = load_oof_file(os.path.join(args.dir, "esm"))
    y_col = next(
        (c for c in ["observed", "y_true", "target", "DMS_score", "y", "actual", "true", "score", "label"] if c in base_df.columns),
        None,
    )
    pred_col = next(
        (c for c in ["oof", "oof_pred", "y_pred", "pred", "prediction"] if c in base_df.columns),
        None,
    )
    if y_col is None or pred_col is None:
        raise KeyError(f"컬럼을 확인해 주세요. 현재 컬럼 목록: {list(base_df.columns)}")

    # 행 순서 정합성 보장을 위해 정렬 기준 확인 (mutant 또는 행 인덱스)
    sort_cols = [c for c in ["pos", "mutant"] if c in base_df.columns]
    if sort_cols:
        base_df = base_df.sort_values(sort_cols).reset_index(drop=True)

    y_true = base_df[y_col].to_numpy()
    y_base = base_df[pred_col].to_numpy()
    positions = base_df["pos"].to_numpy()
    unique_pos = np.unique(positions)
    pos_to_idx = {p: np.where(positions == p)[0] for p in unique_pos}

    rng = np.random.default_rng(args.seed)
    boot_pos_samples = rng.choice(
        unique_pos, size=(args.n_boot, len(unique_pos)), replace=True
    )

    results = []
    for feat in feature_sets:
        if feat == "esm":
            continue
        cand_df = load_oof_file(os.path.join(args.dir, feat))
        if sort_cols:
            cand_df = cand_df.sort_values(sort_cols).reset_index(drop=True)

        if not np.allclose(y_true, cand_df[y_col].to_numpy()):
            raise ValueError(f"{feat}의 정답(y_true) 순서가 esm과 일치하지 않습니다.")

        y_cand = cand_df[pred_col].to_numpy()

        obs_ds = spearmanr(y_true, y_cand).statistic - spearmanr(y_true, y_base).statistic
        obs_dr = np.sqrt(np.mean((y_true - y_cand) ** 2)) - np.sqrt(
            np.mean((y_true - y_base) ** 2)
        )

        ds_boot = np.empty(args.n_boot)
        dr_boot = np.empty(args.n_boot)

        for b in range(args.n_boot):
            idx = np.concatenate([pos_to_idx[p] for p in boot_pos_samples[b]])
            yt, yb, yc = y_true[idx], y_base[idx], y_cand[idx]
            ds_boot[b] = spearmanr(yt, yc).statistic - spearmanr(yt, yb).statistic
            dr_boot[b] = np.sqrt(np.mean((yt - yc) ** 2)) - np.sqrt(
                np.mean((yt - yb) ** 2)
            )

        p_spearman = np.mean(ds_boot <= 0.0)
        p_rmse = np.mean(dr_boot >= 0.0)
        _, p_wilcox = wilcoxon(
            np.abs(y_true - y_base) - np.abs(y_true - y_cand),
            alternative="greater",
        )

        results.append(
            {
                "features": feat,
                "delta_spearman": round(obs_ds, 6),
                "spearman_95CI": f"[{np.percentile(ds_boot, 2.5):+.4f}, {np.percentile(ds_boot, 97.5):+.4f}]",
                "p_spearman": round(p_spearman, 4),
                "delta_rmse": round(obs_dr, 6),
                "rmse_95CI": f"[{np.percentile(dr_boot, 2.5):+.4f}, {np.percentile(dr_boot, 97.5):+.4f}]",
                "p_rmse": round(p_rmse, 4),
                "p_wilcoxon_ae": round(p_wilcox, 4),
            }
        )

    res_df = pd.DataFrame(results)
    print(f"\n[Dir: {args.dir} | Unique positions: {len(unique_pos)} | N: {len(base_df)}]")
    print(res_df.to_string(index=False))

    out_path = args.out or os.path.join(args.dir, "significance.csv")
    res_df.to_csv(out_path, index=False)
    print(f"\n저장 완료: {out_path}")


if __name__ == "__main__":
    main()
