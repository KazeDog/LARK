#!/usr/bin/env python3
"""Evaluate within-reaction regioselectivity site ranking from a trained DeltaG model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from hypermol.data.downstream import ReactionPairCollator, SelectivityDataset
from hypermol.models.selectivity_model import SelectivityPredictionModel
from hypermol.utils.checkpoint import load_checkpoint
from hypermol.utils.config import load_yaml_config
from hypermol.utils.paths import DATA_ROOT, RESULTS_ROOT
from hypermol.utils.runtime import move_to_device


DEFAULT_RUN_DIR = Path(RESULTS_ROOT) / "finetune" / "li_hong"
DEFAULT_SPLIT_ROOT = Path(DATA_ROOT) / "li_hong"
DEFAULT_OUTPUT_ROOT = DEFAULT_RUN_DIR / "site_ranking"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_model(cfg: dict[str, Any]) -> SelectivityPredictionModel:
    model_cfg = cfg.get("model", {})
    return SelectivityPredictionModel(
        model_cfg=model_cfg,
        reaction_repr_mode=cfg.get("reaction_repr_mode", "center"),
        center_source=cfg.get("center_source", "auto"),
        hidden_dim=model_cfg.get("head_hidden_dim", 512),
        dropout=model_cfg.get("dropout", 0.1),
    )


def resolve_config(run_dir: Path, config_path: Path | None) -> dict[str, Any]:
    if config_path is not None:
        return load_yaml_config(str(config_path)).raw
    resolved = run_dir / "config_resolved.json"
    if resolved.exists():
        return load_json(resolved)
    raise FileNotFoundError(f"Could not find config_resolved.json under {run_dir}")


def split_csvs(split_root: Path, split: str) -> list[tuple[str, Path]]:
    if split == "all":
        return [
            ("train", split_root / "train_split.csv"),
            ("valid", split_root / "val_split.csv"),
            ("test", split_root / "test_split.csv"),
        ]
    filename = "val_split.csv" if split == "valid" else f"{split}_split.csv"
    return [(split, split_root / filename)]


def predict_split(
    cfg: dict[str, Any],
    run_dir: Path,
    split_root: Path,
    split: str,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    molecule_store = split_root / "molecule_store.pkl"
    if not molecule_store.exists():
        raise FileNotFoundError(f"Missing molecule store: {molecule_store}")

    model = build_model(cfg).to(device)
    checkpoint = load_checkpoint(str(ckpt_path), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    frames: list[pd.DataFrame] = []
    for split_label, csv_path in split_csvs(split_root, split):
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        dataset = SelectivityDataset(
            split_csv_path=str(csv_path),
            molecule_store_path=str(molecule_store),
            target_column=cfg.get("data", {}).get("target_column", "selectivity"),
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=ReactionPairCollator(task="selectivity"),
            pin_memory=device.type == "cuda",
        )
        preds: list[float] = []
        targets: list[float] = []
        with torch.no_grad():
            for batch in loader:
                if not batch:
                    continue
                batch = move_to_device(batch, device)
                out = model(batch)
                preds.extend(out["mean"].detach().cpu().view(-1).tolist())
                targets.extend(batch["selectivity"].detach().cpu().view(-1).tolist())
        if len(preds) != len(df):
            raise RuntimeError(f"Prediction count mismatch for {csv_path}: {len(preds)} vs {len(df)}")
        df = df.copy()
        df["eval_split"] = split_label
        df["y_true"] = targets
        df["y_pred"] = preds
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def pearson(values_a: list[float], values_b: list[float]) -> float:
    if len(values_a) < 2:
        return float("nan")
    sa = pd.Series(values_a, dtype=float)
    sb = pd.Series(values_b, dtype=float)
    if sa.nunique() < 2 or sb.nunique() < 2:
        return float("nan")
    value = sa.corr(sb, method="pearson")
    return float(value) if value == value else float("nan")


def spearman(values_a: list[float], values_b: list[float]) -> float:
    if len(values_a) < 2:
        return float("nan")
    sa = pd.Series(values_a, dtype=float)
    sb = pd.Series(values_b, dtype=float)
    if sa.nunique() < 2 or sb.nunique() < 2:
        return float("nan")
    value = sa.corr(sb, method="spearman")
    return float(value) if value == value else float("nan")


def ranking_metrics(
    df: pd.DataFrame,
    group_column: str,
    site_column: str,
    gap_threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for group_id, group in df.groupby(group_column, sort=True):
        group = group.copy()
        if len(group) < 2:
            continue
        resolved_site_col = site_column if site_column in group.columns else "ArR_n"
        true_sorted = group.sort_values(["y_true", resolved_site_col], ascending=[True, True])
        pred_sorted = group.sort_values(["y_pred", resolved_site_col], ascending=[True, True])
        true_best_site = str(true_sorted.iloc[0][resolved_site_col])
        pred_best_site = str(pred_sorted.iloc[0][resolved_site_col])
        true_best_pred_rank = [str(value) for value in pred_sorted[resolved_site_col].tolist()].index(true_best_site) + 1
        true_values = true_sorted["y_true"].astype(float).tolist()
        pred_values = true_sorted["y_pred"].astype(float).tolist()
        true_gap = float(true_sorted.iloc[1]["y_true"] - true_sorted.iloc[0]["y_true"])
        pred_gap = float(pred_sorted.iloc[1]["y_pred"] - pred_sorted.iloc[0]["y_pred"])
        true_high = true_gap >= gap_threshold
        pred_high = pred_gap >= gap_threshold
        rows.append(
            {
                "group": group_id,
                "n_sites": int(len(group)),
                "true_best_site": true_best_site,
                "pred_best_site": pred_best_site,
                "top1_correct": int(true_best_site == pred_best_site),
                "top2_hit": int(true_best_pred_rank <= 2),
                "true_best_pred_rank": int(true_best_pred_rank),
                "reciprocal_rank": 1.0 / float(true_best_pred_rank),
                "true_gap": true_gap,
                "pred_gap": pred_gap,
                "true_high_selectivity": int(true_high),
                "pred_high_selectivity": int(pred_high),
                "degree_correct": int(true_high == pred_high),
                "site_and_degree_correct": int(true_best_site == pred_best_site and true_high == pred_high),
                "spearman": spearman(true_values, pred_values),
                "pearson": pearson(true_values, pred_values),
                "eval_rows": ",".join(str(value) for value in group.index.tolist()),
            }
        )
    detail = pd.DataFrame(rows)
    if detail.empty:
        raise ValueError(f"No groups with at least two candidate sites were found using {group_column}.")

    def mean_float(column: str) -> float:
        values = pd.to_numeric(detail[column], errors="coerce")
        return float(values.mean())

    summary = {
        "n_groups": int(len(detail)),
        "n_candidate_rows": int(df.shape[0]),
        "site_top1_accuracy": mean_float("top1_correct"),
        "site_top2_hit_rate": mean_float("top2_hit"),
        "mean_reciprocal_rank": mean_float("reciprocal_rank"),
        "degree_accuracy": mean_float("degree_correct"),
        "site_and_degree_accuracy": mean_float("site_and_degree_correct"),
        "mean_spearman": mean_float("spearman"),
        "mean_pearson": mean_float("pearson"),
        "mean_true_gap": mean_float("true_gap"),
        "mean_pred_gap": mean_float("pred_gap"),
        "gap_threshold_kcal_mol": float(gap_threshold),
    }
    return summary, detail


def resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "valid", "test", "all"), default="test")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--group-column", default="R_Ar_n")
    parser.add_argument("--site-column", default="React_sites_Ar_R")
    parser.add_argument("--gap-threshold", type=float, default=1.42)
    args = parser.parse_args()

    device = resolve_device(args.device)
    cfg = resolve_config(args.run_dir, args.config)
    predictions = predict_split(
        cfg=cfg,
        run_dir=args.run_dir,
        split_root=args.split_root,
        split=args.split,
        device=device,
        batch_size=args.batch_size,
    )
    summary, ranking_detail = ranking_metrics(
        predictions,
        group_column=args.group_column,
        site_column=args.site_column,
        gap_threshold=args.gap_threshold,
    )
    summary.update(
        {
            "run_dir": str(args.run_dir),
            "split_root": str(args.split_root),
            "split": args.split,
            "device": str(device),
            "group_column": args.group_column,
            "site_column": args.site_column,
        }
    )

    out_dir = args.output_root
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / f"predictions_{args.split}.csv"
    detail_path = out_dir / f"site_ranking_detail_{args.split}.csv"
    summary_path = out_dir / f"summary_{args.split}.json"
    predictions.to_csv(predictions_path, index=False)
    ranking_detail.to_csv(detail_path, index=False)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
