"""Run an end-to-end CPU integration check for preprocessing, pretraining, and fine-tuning."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
from rdkit import Chem
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOX21_TASKS = (
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
)


def run(arguments: list[str], env: dict[str, str]) -> None:
    completed = subprocess.run(
        [sys.executable, *arguments],
        env=env,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(f"Command failed: {arguments}\n{completed.stdout[-12000:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-model",
        action="store_true",
        help="Run the check with the 256-dimensional, six-layer encoders instead of the compact test dimensions.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="lark-check-") as temporary:
        bundled_ckpt = ROOT / "checkpoints/best.pt"
        assert bundled_ckpt.is_file(), f"Missing bundled checkpoint: {bundled_ckpt}"
        state_dict = torch.load(bundled_ckpt, map_location="cpu", weights_only=True)
        assert isinstance(state_dict, dict) and len(state_dict) > 0
        print("PASS: bundled checkpoints/best.pt verified (weights_only=True)", flush=True)

        work = Path(temporary)
        env = dict(
            os.environ,
            HYPERMOL_PROJECT_ROOT=str(ROOT),
            HYPERMOL_DATA_ROOT=str(work / "data"),
            HYPERMOL_RESULTS_ROOT=str(work / "results"),
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            PYTHONDONTWRITEBYTECODE="1",
        )
        env.pop("HYPERMOL_SERVER", None)
        env["PYTHONPATH"] = str(ROOT / "src")

        reactions = []
        for n in range(2, 18):
            reactant = "[CH3:1]" + "".join(f"[CH2:{j}]" for j in range(2, n + 1)) + f"[OH:{n + 1}]"
            product = "[CH3:1]" + "".join(f"[CH2:{j}]" for j in range(2, n)) + f"[CH:{n}]=[O:{n + 1}]"
            reactions.append(
                {
                    "reactant_smiles": reactant,
                    "prod_smiles": product,
                    "unmapped_components": "CCO",
                }
            )
        raw_pretrain = work / "raw_pretrain"
        raw_pretrain.mkdir()
        pd.DataFrame(reactions[:12]).to_csv(raw_pretrain / "train.csv", index=False)
        pd.DataFrame(reactions[12:]).to_csv(raw_pretrain / "test.csv", index=False)
        run(
            [
                "scripts/prepare_pretrain.py",
                "--raw-root",
                str(raw_pretrain),
                "--output-root",
                str(work / "data/pretrain"),
                "--workers",
                "1",
                "--map-size-gb",
                "1",
            ],
            env,
        )
        print("PASS: mapped reaction and context preprocessing", flush=True)

        smiles = ["C1" + "C" * n + "1" for n in range(2, 12)]
        smiles += ["N1" + "C" * n + "1" for n in range(2, 12)]
        assert all(Chem.MolFromSmiles(s) is not None for s in smiles)
        tox21_rows = {"smiles": smiles}
        for task_idx, task_name in enumerate(TOX21_TASKS):
            tox21_rows[task_name] = [(row_idx + task_idx) % 2 for row_idx in range(len(smiles))]
        tox21_csv = work / "tox21_check.csv"
        pd.DataFrame(tox21_rows).to_csv(tox21_csv, index=False)
        run(
            [
                "-m",
                "hypermol.data.process_moleculenet",
                "--dataset",
                "tox21",
                "--raw_csv",
                str(tox21_csv),
                "--output_root",
                str(work / "data/tox21"),
                "--map_size_gb",
                "1",
            ],
            env,
        )

        regio_rows = []
        for grp in range(5):
            substrate = "c1ccncc1" if grp % 2 == 0 else "c1cccnc1"
            radical = "C" * (grp + 2)
            for site_idx in range(3):
                prod = f"{radical}c1ccnc(C)c1" if site_idx == 0 else f"c1cc({radical})ncc1" if site_idx == 1 else f"c1cnc({radical})cc1"
                regio_rows.append(
                    {
                        "rxn": f"{substrate}.{radical}>O>{prod}",
                        "DG_TS": 12.0 + grp * 0.5 + site_idx * 1.6,
                        "R_Ar_n": f"rxn_group_{grp}",
                        "React_sites_Ar_R": f"site_{site_idx}",
                    }
                )
        regio_csv = work / "li_hong_check.csv"
        pd.DataFrame(regio_rows).to_csv(regio_csv, index=False)
        run(
            [
                "-m",
                "hypermol.data.process_selectivity",
                "--input_path",
                str(regio_csv),
                "--output_root",
                str(work / "data/li_hong"),
                "--dataset_name",
                "li_hong_regio_dg",
                "--target_column",
                "DG_TS",
                "--reaction_column",
                "rxn",
                "--target_mode",
                "raw",
                "--group_split_column",
                "R_Ar_n",
                "--val_ratio",
                "0.2",
                "--test_ratio",
                "0.2",
                "--seed",
                "42",
            ],
            env,
        )
        print("PASS: Tox21 property and Li/Hong selectivity preprocessing", flush=True)

        written_configs: dict[str, Path] = {}
        for filename, module in (
            ("pretrain", "pretrain"),
            ("finetune_tox21", "finetune_property"),
            ("finetune_li_hong", "finetune_selectivity"),
        ):
            config = yaml.safe_load((ROOT / "configs" / f"{filename}.yaml").read_text(encoding="utf-8"))
            config.update(gpu=-1, epochs=1, batch_size=2, num_workers=0)
            for key in config["model"]:
                if args.full_model:
                    continue
                if key.endswith("num_layers") or key == "hg_layers":
                    config["model"][key] = 1
                elif key.endswith("num_heads"):
                    config["model"][key] = 4
                elif key.endswith("dim") or key.endswith("hidden_size") or key.endswith("num_kernel"):
                    config["model"][key] = 32
            if filename == "pretrain":
                config["validation"]["fraction"] = 0.2
                config["split_integrity"]["cache_dir"] = str(work / "split_cache")
            elif not args.full_model:
                config["pretrain_path"] = str(work / "results/pretrain/lark/best.pt")
            cfg_path = work / f"{filename}.yaml"
            cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            written_configs[filename] = cfg_path
            run(["-m", f"hypermol.training.{module}", "--config", str(cfg_path), "--max_steps", "1"], env)
            print(f"PASS: {module} forward/backward, validation and checkpoint I/O", flush=True)

        for task in ("tox21", "li_hong"):
            assert (work / "results/finetune" / task / "best.pt").is_file()
            metrics = json.loads((work / "results/finetune" / task / "final_metrics.json").read_text(encoding="utf-8"))
            assert metrics

        run(
            [
                "scripts/evaluate_site_ranking.py",
                "--run-dir",
                str(work / "results/finetune/li_hong"),
                "--split-root",
                str(work / "data/li_hong"),
                "--config",
                str(written_configs["finetune_li_hong"]),
                "--split",
                "test",
                "--device",
                "cpu",
                "--output-root",
                str(work / "results/finetune/li_hong/site_ranking"),
            ],
            env,
        )
        ranking_summary = json.loads(
            (work / "results/finetune/li_hong/site_ranking/summary_test.json").read_text(encoding="utf-8")
        )
        assert ranking_summary["n_groups"] >= 1
        print("PASS: regioselectivity site-ranking evaluation", flush=True)
        print("PASS: complete integration check; temporary artifacts removed on exit", flush=True)


if __name__ == "__main__":
    main()
