"""Selectivity regression fine-tuning entrypoint."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import sys

SRC_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "finetune_li_hong.yaml"

from torch.optim import AdamW

from hypermol.data.downstream import SelectivityDataset
from hypermol.losses.downstream_loss import YieldRegressionLoss
from hypermol.models.selectivity_model import SelectivityPredictionModel
from hypermol.training.downstream_common import build_pair_loader, run_downstream_epoch
from hypermol.utils.checkpoint import (
    capture_rng_state,
    checkpoint_sha256,
    load_checkpoint_if_available,
    restore_rng_state,
    save_checkpoint,
)
from hypermol.utils.config import load_yaml_config
from hypermol.utils.pretrained import (
    freeze_module_parameters,
    load_fusion_backbone_weights,
    load_molecular_encoder_weights,
    parameter_trainability_summary,
)
from hypermol.utils.runtime import build_summary_writer, get_device, set_seed
from hypermol.utils.train_logging import (
    append_epoch_metrics,
    format_lrs,
    format_metric_payload,
    log_best_model,
    log_config,
    log_epoch_summary,
    logger,
    setup_training_logger,
    write_json,
    write_metrics_json,
)


def _split_csv(data_cfg: dict, split: str) -> str:
    key = f"{split}_csv"
    if key in data_cfg:
        return data_cfg[key]
    filename = "val_split.csv" if split == "valid" else f"{split}_split.csv"
    return os.path.join(data_cfg["data_root"], filename)


def normalize_selectivity_split_name(value: str, default_prefix: str = "split") -> str:
    text = str(value).strip().lower()
    if text == "":
        return ""
    if text.isdigit():
        text = f"{default_prefix}{text}"
    if "/" in text or "\\" in text or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", text):
        raise ValueError(f"Selectivity split name must be a simple directory name, got: {value}")
    return text


def apply_selectivity_split_override(cfg: dict, selectivity_split: str, default_prefix: str = "split") -> None:
    split_name = normalize_selectivity_split_name(selectivity_split, default_prefix=default_prefix)
    if not split_name:
        return
    data_cfg = cfg["data"]
    processed_root = data_cfg.get("processed_root")
    if not processed_root:
        if "data_root" not in data_cfg:
            raise ValueError("Selectivity config requires data.processed_root when using data.selectivity_split.")
        current_root = data_cfg["data_root"]
        basename = os.path.basename(current_root).lower()
        processed_root = os.path.dirname(current_root) if re.fullmatch(r"[a-z]+[0-9]+", basename) else current_root
    data_root = os.path.join(processed_root, split_name)
    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"Selectivity dataset split does not exist: {data_root}")

    data_cfg["selectivity_split"] = split_name
    data_cfg["data_root"] = data_root
    data_cfg["molecule_store"] = os.path.join(data_root, "molecule_store.pkl")
    data_cfg["train_csv"] = os.path.join(data_root, "train_split.csv")
    data_cfg["valid_csv"] = os.path.join(data_root, "val_split.csv")
    data_cfg["test_csv"] = os.path.join(data_root, "test_split.csv")

    save_dir = cfg.get("save_dir", "")
    if save_dir:
        base_name = os.path.basename(save_dir).lower()
        cfg["save_dir"] = (
            os.path.join(os.path.dirname(save_dir), split_name)
            if re.fullmatch(r"[a-z]+[0-9]+", base_name)
            else os.path.join(save_dir, split_name)
        )


def build_loaders(cfg: dict):
    data_cfg = cfg["data"]
    molecule_store = data_cfg.get("molecule_store", os.path.join(data_cfg["data_root"], "molecule_store.pkl"))
    target_column = data_cfg.get("target_column", "selectivity")
    datasets = {
        split: SelectivityDataset(
            split_csv_path=_split_csv(data_cfg, split),
            molecule_store_path=molecule_store,
            target_column=target_column,
        )
        for split in ("train", "valid", "test")
    }
    return {
        "train": build_pair_loader(datasets["train"], cfg, task="selectivity", shuffle=True),
        "valid": build_pair_loader(datasets["valid"], cfg, task="selectivity", shuffle=False),
        "test": build_pair_loader(datasets["test"], cfg, task="selectivity", shuffle=False),
    }


def build_model(cfg: dict) -> SelectivityPredictionModel:
    model_cfg = cfg.get("model", {})
    return SelectivityPredictionModel(
        model_cfg=model_cfg,
        reaction_repr_mode=cfg.get("reaction_repr_mode", "center"),
        center_source=cfg.get("center_source", "auto"),
        hidden_dim=model_cfg.get("head_hidden_dim", 512),
        dropout=model_cfg.get("dropout", 0.1),
    )


def get_selectivity_early_stop_settings(cfg: dict) -> tuple[int, float]:
    patience = int(cfg.get("early_stop_patience", 0) or 0)
    min_delta = float(cfg.get("early_stop_min_delta", 0.0) or 0.0)
    if patience < 0:
        raise ValueError("early_stop_patience must be >= 0.")
    if min_delta < 0:
        raise ValueError("early_stop_min_delta must be >= 0.")
    return patience, min_delta


def get_selectivity_selection_score(val_metrics: dict) -> float:
    if "r2" not in val_metrics:
        raise ValueError("Validation metrics do not contain r2; cannot select best model by val_r2.")
    return float(val_metrics["r2"])


def is_selectivity_r2_improved(val_r2: float, best_val_r2: float, min_delta: float = 0.0) -> bool:
    return float(val_r2) > float(best_val_r2) + float(min_delta)


def resume_checkpoint_is_terminal_early_stop(
    checkpoint: dict | None,
    early_stop_patience: int,
) -> bool:
    return bool(
        checkpoint
        and int(early_stop_patience) > 0
        and int(checkpoint.get("early_stop_bad_epochs", 0) or 0) >= int(early_stop_patience)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--resume_path", default="")
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--selectivity_split", default="", help="Processed split directory to run, e.g. split1.")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config).raw
    data_cfg = cfg.get("data", {})
    configured_split = cfg.get("selectivity_split") or data_cfg.get("selectivity_split", "")
    default_split_prefix = data_cfg.get("split_prefix", "split")
    apply_selectivity_split_override(
        cfg,
        args.selectivity_split or configured_split,
        default_prefix=default_split_prefix,
    )
    run_name = cfg.get("run_name") or datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(cfg["save_dir"], run_name)
    log_path = setup_training_logger(save_dir)
    log_config(cfg, title="Selectivity Regression Configuration")
    write_json(os.path.join(save_dir, "config_resolved.json"), cfg)
    logger.info("Run directory: {}", save_dir)
    logger.info("Training log: {}", log_path)
    device = get_device(cfg.get("gpu", -1))
    set_seed(cfg.get("seed", 42), deterministic=cfg.get("deterministic", False), device=device)
    logger.info("Device: {}", device)

    loaders = build_loaders(cfg)
    model = build_model(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    loss_cfg = dict(cfg.get("loss", {}))
    loss_cfg.setdefault("target_key", "selectivity")
    criterion = YieldRegressionLoss(**loss_cfg).to(device)

    ckpt = load_checkpoint_if_available(args.resume_path, map_location="cpu")
    start_epoch = 1
    best_loss = float("inf")
    best_score = float("-inf")
    best_epoch = 0
    best_val_metrics = {}
    best_test_metrics = {}
    early_stop_bad_epochs = 0
    early_stop_patience, early_stop_min_delta = get_selectivity_early_stop_settings(cfg)
    test_every_epoch = bool(cfg.get("test_every_epoch", False))
    if ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_loss = ckpt.get("best_loss", best_loss)
        best_score = float(ckpt.get("best_score", ckpt.get("best_val_r2", best_score)))
        if best_score == float("-inf"):
            metric_source = ckpt.get("best_val_metrics") or ckpt.get("val_metrics") or {}
            if "r2" in metric_source:
                best_score = float(metric_source["r2"])
        best_epoch = int(ckpt.get("best_epoch", 0) or 0)
        best_val_metrics = ckpt.get("best_val_metrics", {}) or {}
        best_test_metrics = ckpt.get("best_test_metrics", {}) or {}
        early_stop_bad_epochs = int(ckpt.get("early_stop_bad_epochs", 0) or 0)
        if ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"])
        logger.info(
            "Resumed from {} | start_epoch={} | best_val_r2={:.4f} | best_epoch={} | early_stop_bad_epochs={}",
            args.resume_path,
            start_epoch,
            best_score,
            best_epoch,
            early_stop_bad_epochs,
        )
    elif cfg.get("pretrain_path"):
        if getattr(model, "backbone_type", "") == "hypergraph":
            result = load_fusion_backbone_weights(model, cfg["pretrain_path"], map_location="cpu", strict=False)
            logger.info(
                "Loaded pretrained FusionBackbone from {} | loaded_keys={} | missing={} | unexpected={}",
                cfg["pretrain_path"],
                result["loaded_keys"],
                len(result["missing"]),
                len(result["unexpected"]),
            )
            freeze_module = model.backbone
            freeze_name = "FusionBackbone"
        else:
            result = load_molecular_encoder_weights(model, cfg["pretrain_path"], map_location="cpu", strict=False)
            logger.info(
                "Loaded pretrained MolecularEncoder from {} | loaded_keys={} | missing={} | unexpected={}",
                cfg["pretrain_path"],
                result["loaded_keys"],
                len(result["missing"]),
                len(result["unexpected"]),
            )
            freeze_module = model.backbone.encoder
            freeze_name = "MolecularEncoder"
        if cfg.get("freeze_pretrained", False):
            freeze_stats = freeze_module_parameters(freeze_module)
            train_stats = parameter_trainability_summary(model)
            logger.info(
                "Frozen pretrained {} | frozen_params={} | trainable_params={} | total_params={}",
                freeze_name,
                freeze_stats["frozen_params"],
                train_stats["trainable_params"],
                train_stats["total_params"],
            )
        else:
            logger.info("Pretrained {} remains trainable.", freeze_name)

    if early_stop_patience > 0:
        logger.info(
            "Early stopping enabled | monitor=val_r2 | mode=max | patience={} | min_delta={:.6g}",
            early_stop_patience,
            early_stop_min_delta,
        )
    else:
        logger.info("Early stopping disabled | set early_stop_patience > 0 to enable.")
    logger.info(
        "Test evaluation policy | {}",
        "every_epoch" if test_every_epoch else "best_checkpoint_once",
    )

    writer = build_summary_writer(os.path.join(save_dir, "tb"))
    last_test_metrics = {}
    resume_is_terminal = resume_checkpoint_is_terminal_early_stop(ckpt, early_stop_patience)
    if resume_is_terminal:
        logger.info(
            "Resume checkpoint already satisfies early stop ({}/{} bad epochs); "
            "skipping further optimization and evaluating existing best.pt.",
            early_stop_bad_epochs,
            early_stop_patience,
        )

    epoch_range = range(0) if resume_is_terminal else range(start_epoch, cfg["epochs"] + 1)
    for epoch in epoch_range:
        logger.info("[Epoch {}] current lrs: {}", epoch, format_lrs(optimizer))
        train_loss, train_metrics = run_downstream_epoch(
            "selectivity",
            model,
            loaders["train"],
            criterion,
            device,
            optimizer,
            max_steps=args.max_steps,
            desc=f"Epoch {epoch}/{cfg['epochs']} [Train]",
        )
        val_loss, val_metrics = run_downstream_epoch(
            "selectivity",
            model,
            loaders["valid"],
            criterion,
            device,
            optimizer=None,
            max_steps=args.max_steps,
            desc=f"Epoch {epoch}/{cfg['epochs']} [Valid]",
        )
        test_loss = None
        test_metrics = {}
        if test_every_epoch:
            test_loss, test_metrics = run_downstream_epoch(
                "selectivity",
                model,
                loaders["test"],
                criterion,
                device,
                optimizer=None,
                max_steps=args.max_steps,
                desc=f"Epoch {epoch}/{cfg['epochs']} [Test]",
            )
            last_test_metrics = test_metrics
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/valid", val_loss, epoch)
        if test_loss is not None:
            writer.add_scalar("loss/test", test_loss, epoch)
        if "r2" in val_metrics:
            writer.add_scalar("metric/valid_r2", float(val_metrics["r2"]), epoch)
        if "r2" in test_metrics:
            writer.add_scalar("metric/test_r2", float(test_metrics["r2"]), epoch)
        val_r2 = get_selectivity_selection_score(val_metrics)
        is_best = is_selectivity_r2_improved(val_r2, best_score, early_stop_min_delta)
        if is_best:
            best_score = val_r2
            best_loss = val_loss
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_test_metrics = test_metrics if test_every_epoch else {}
            early_stop_bad_epochs = 0
        else:
            early_stop_bad_epochs += 1
        state = {
            "epoch": epoch,
            "max_steps": int(args.max_steps),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_loss": best_loss,
            "best_score": best_score,
            "best_metric": "val_r2",
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "best_test_metrics": best_test_metrics,
            "early_stop_bad_epochs": early_stop_bad_epochs,
            "early_stop_patience": early_stop_patience,
            "early_stop_min_delta": early_stop_min_delta,
            "early_stop_monitor": "val_r2",
            "rng_state": capture_rng_state(),
            "config": cfg,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "test_loss": test_loss,
        }
        save_checkpoint(os.path.join(save_dir, "latest.pt"), state)
        if is_best:
            logger.info(
                "NEW BEST MODEL | monitor=val_r2 | mode=max | epoch={} | score={:.4f} | val_loss={:.4f}",
                epoch,
                best_score,
                float(val_loss),
            )
            if test_every_epoch:
                log_best_model(epoch, val_loss, val_metrics, test_loss, test_metrics)
            save_checkpoint(os.path.join(save_dir, "best.pt"), state)
        log_epoch_summary(epoch, cfg["epochs"], train_loss, val_loss, train_metrics, val_metrics, test_metrics)
        append_epoch_metrics(
            os.path.join(save_dir, "epoch_metrics.csv"),
            epoch,
            train_loss,
            val_loss,
            best_loss,
            is_best,
            train_metrics,
            val_metrics,
            test_loss,
            test_metrics,
        )
        if early_stop_patience > 0:
            logger.info(
                "Early stopping status | monitor=val_r2 | bad_epochs={}/{} | best_val_r2={:.4f} | best_epoch={}",
                early_stop_bad_epochs,
                early_stop_patience,
                best_score,
                best_epoch,
            )
            if early_stop_bad_epochs >= early_stop_patience:
                logger.info(
                    "EARLY STOP | monitor=val_r2 | epoch={} | best_epoch={} | best_val_r2={:.4f} | patience={}",
                    epoch,
                    best_epoch,
                    best_score,
                    early_stop_patience,
                )
                break
        if args.max_steps > 0:
            break

    if not test_every_epoch:
        best_path = os.path.join(save_dir, "best.pt")
        selected = load_checkpoint_if_available(best_path, map_location="cpu")
        if not selected:
            raise RuntimeError(f"Validation-only selection did not produce a checkpoint: {best_path}")
        model.load_state_dict(selected["model_state_dict"])
        test_loss, best_test_metrics = run_downstream_epoch(
            "selectivity",
            model,
            loaders["test"],
            criterion,
            device,
            optimizer=None,
            max_steps=args.max_steps,
            desc=f"Selected epoch {best_epoch} [Test]",
        )
        last_test_metrics = best_test_metrics
        logger.info(
            "Final test | checkpoint={} | epoch={} | loss={:.4f} | metrics={}",
            best_path,
            best_epoch,
            float(test_loss),
            format_metric_payload(best_test_metrics),
        )

    writer.flush()
    writer.close()
    result = {
        "save_dir": save_dir,
        "best_metric": "val_r2",
        "best_score": best_score,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "best_val_metrics": best_val_metrics,
        "best_test_metrics": best_test_metrics,
        "last_test_metrics": last_test_metrics,
        "test_metrics": best_test_metrics,
        "test_evaluation": "every_epoch" if test_every_epoch else "best_checkpoint_once",
        "test_evaluation_checkpoint": "best.pt",
        "checkpoint_selection_source": "validation_r2_only",
        "max_steps": int(args.max_steps),
        "best_checkpoint_sha256": checkpoint_sha256(os.path.join(save_dir, "best.pt")),
    }
    write_metrics_json(os.path.join(save_dir, "final_metrics.json"), result)
    logger.info("Final best test metrics: {}", format_metric_payload(best_test_metrics))
    print(format_metric_payload(result))


if __name__ == "__main__":
    main()
