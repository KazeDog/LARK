# Unifying molecular and reaction representations via bond–electron pretraining with LARK

![LARK model architecture (Figure 1)](assets/figure1.png)

Official PyTorch implementation of **LARK**.

LARK (**L**earning **A**tom–molecule–**R**eaction **K**nowledge) is a unified pretraining framework for molecular and reaction representation learning. By predicting bidirectional bond–electron (ΔBE) changes and integrating chemical structure across atomic, molecular, and reaction levels through role-aware hierarchical hypergraph interactions, LARK transfers a single pretrained backbone to both single-molecule property prediction and multi-component reaction modeling.

## Installation

LARK targets Python 3.12 on Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

The distribution installs as `lark-chem` and provides the `hypermol` Python module (including PyTorch 2.8.0, PyTorch Geometric 2.7.0, and RDKit 2024.9.4). Optional TensorBoard support can be installed via `python -m pip install '.[logging]'`.

Verify the installation on CPU:

```bash
python scripts/check_install.py
```

This runs reaction and molecular preprocessing, pretraining, checkpoint saving, pretrained weight transfer, downstream fine-tuning, and regioselectivity site ranking end-to-end in a temporary directory. Pass `--full-model` to run the same verification with the full 256-dimensional, six-layer architecture:

```bash
python scripts/check_install.py --full-model
```

## Environment Setup

Configure project, data, and output directories from the repository root:

```bash
export HYPERMOL_PROJECT_ROOT="$PWD"
export HYPERMOL_DATA_ROOT="$PWD/data"
export HYPERMOL_RESULTS_ROOT="$PWD/results"
unset HYPERMOL_SERVER
```

Downstream configurations load the bundled pretrained LARK checkpoint from `$HYPERMOL_PROJECT_ROOT/checkpoints/best.pt` by default and write fine-tuning outputs under `$HYPERMOL_RESULTS_ROOT/finetune/`.

## Pretraining

### Data Preparation

Provide `data/raw_pretrain/train.csv` and `data/raw_pretrain/test.csv` with the following columns:

| Column | Description |
|---|---|
| `reactant_smiles` | Dot-separated atom-mapped reactant components |
| `prod_smiles` | Dot-separated atom-mapped product components |
| `unmapped_components` | Dot-separated unmapped reaction context components (may be empty) |

Atom map indices must be positive, unique within each reaction side, and consistent across reactants and products so that bond–electron changes are well defined. Build the mapped-core and context LMDB feature stores with:

```bash
python scripts/prepare_pretrain.py \
  --raw-root "$HYPERMOL_DATA_ROOT/raw_pretrain" \
  --output-root "$HYPERMOL_DATA_ROOT/pretrain" \
  --workers 4 \
  --map-size-gb 64
```

### Model Pretraining

Run single-GPU pretraining with [configs/pretrain.yaml](configs/pretrain.yaml):

```bash
python -m hypermol.training.pretrain --config configs/pretrain.yaml
```

For multi-GPU DistributedDataParallel training (for example across 2 GPUs, setting `batch_size: 4` in `configs/pretrain.yaml` to maintain a global batch of 8 reactions / 16 directed views):

```bash
torchrun --standalone --nproc_per_node=2 \
  -m hypermol.training.pretrain_ddp --config configs/pretrain.yaml
```

Training automatically holds out a group-disjoint 5% validation split from the training corpus and saves the validation-selected checkpoint to `results/pretrain/lark/best.pt` (resumable from `latest.pt` via `--resume_path`). To fine-tune from a newly pretrained checkpoint instead of `checkpoints/best.pt`, set `pretrain_path: ${RESULTS_ROOT}/pretrain/lark/best.pt` in the fine-tuning YAML.

## Downstream Fine-Tuning

### 1. Molecular Toxicity Classification (Tox21)

Place `tox21.csv.gz` (from MoleculeNet) under `data/raw_tox21/`, build the SMILES-derived molecular graph store and Bemis–Murcko scaffold splits, and fine-tune the pretrained molecular encoder across the 12 nuclear-receptor and stress-response assays using [configs/finetune_tox21.yaml](configs/finetune_tox21.yaml):

```bash
python -m hypermol.data.process_moleculenet \
  --dataset tox21 \
  --raw_csv "$HYPERMOL_DATA_ROOT/raw_tox21/tox21.csv.gz" \
  --output_root "$HYPERMOL_DATA_ROOT/tox21"

python -m hypermol.training.finetune_property \
  --config configs/finetune_tox21.yaml
```

Checkpoints are selected by validation macro ROC-AUC and evaluated on the test split, saving results to `results/finetune/tox21/final_metrics.json`.

### 2. Radical C–H Regioselectivity and Site Ranking (Li/Hong)

Place `Canonicalized_SMILES_Reactions_input_data.csv` under `data/raw_li_hong/`, prepare the 70/30 split (holding out 7% of the table for validation early stopping), and fine-tune the full reaction hypergraph backbone (`backbone_type: hypergraph`) for activation free-energy ($\Delta G^\ddagger$) regression using [configs/finetune_li_hong.yaml](configs/finetune_li_hong.yaml):

```bash
python -m hypermol.data.process_selectivity \
  --input_path "$HYPERMOL_DATA_ROOT/raw_li_hong/Canonicalized_SMILES_Reactions_input_data.csv" \
  --output_root "$HYPERMOL_DATA_ROOT/li_hong" \
  --dataset_name li_hong_regio_dg \
  --target_column DG_TS \
  --reaction_column rxn \
  --target_mode raw \
  --val_ratio 0.07 \
  --test_ratio 0.30 \
  --seed 42

python -m hypermol.training.finetune_selectivity \
  --config configs/finetune_li_hong.yaml
```

Test $\Delta G^\ddagger$ regression metrics ($R^2$, MAE, and RMSE) are saved to `results/finetune/li_hong/final_metrics.json`. To evaluate within-substrate C–H site-ranking accuracy (Top-1, Top-2, and MRR) from the validation-selected checkpoint:

```bash
python scripts/evaluate_site_ranking.py \
  --config configs/finetune_li_hong.yaml \
  --split test
```

Site-ranking summaries and per-reaction predictions are written to `results/finetune/li_hong/site_ranking/`.

## Repository Structure

```text
checkpoints/
  best.pt                 Pretrained LARK backbone weights (state_dict)
configs/
  pretrain.yaml           Bidirectional bond–electron pretraining configuration
  finetune_tox21.yaml     Tox21 multi-task molecular classification (seed 42)
  finetune_li_hong.yaml   Li/Hong reaction hypergraph regioselectivity regression (seed 42)
scripts/
  prepare_pretrain.py     Pretraining LMDB graph-store builder
  evaluate_site_ranking.py Within-reaction C–H site-ranking evaluator
  check_install.py        End-to-end CPU integration check
src/hypermol/
  data/                   Molecular graph features, BE matrices, datasets, and collators
  models/                 Molecular encoder, directed HyperGT backbone, and task heads
  losses/                 Pretraining and downstream training objectives
  training/               Pretraining and fine-tuning entrypoints
  utils/                  Configuration, checkpointing, metrics, and runtime helpers
```
