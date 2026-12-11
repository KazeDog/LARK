"""Prepare enantio- and regioselectivity regression datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import re
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd
from rdkit import Chem
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from hypermol.data.preprocess import mol_to_data_pretrain


R_KCAL_MOL_K = 0.00198720425864083
TABLE_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xls"}
TARGET_CANDIDATES = (
    "selectivity",
    "ee",
    "ee_percent",
    "ee (%)",
    "%ee",
    "enantioselectivity",
    "delta_g",
    "deltag",
    "dg",
    "gibbs_free_energy",
    "free_energy",
    "free_energy_barrier",
    "barrier",
    "barrier_kcal_mol",
    "delta_delta_g",
    "ddg",
    "deltadeltag",
    "target",
    "output",
)
REACTION_CANDIDATES = ("reaction_smiles", "mapped_smiles", "canonical_smiles", "smiles", "reaction")
REACTANT_CANDIDATES = (
    "reactant_smiles",
    "reactants",
    "reactant",
    "substrate_smiles",
    "substrate",
    "imine_smiles",
    "n_acylimine_smiles",
    "n_acyl_imine_smiles",
    "thiol_smiles",
    "nucleophile_smiles",
)
PRODUCT_CANDIDATES = ("product_smiles", "products", "product", "prod_smiles")
AUX_CANDIDATES = (
    "template_smiles",
    "aux_smiles",
    "catalyst_smiles",
    "catalyst",
    "chiral_catalyst_smiles",
    "cpa_smiles",
    "acid_smiles",
    "additive_smiles",
    "additive",
    "ligand_smiles",
    "ligand",
    "base_smiles",
    "base",
    "solvent_smiles",
    "solvent",
    "reagent_smiles",
    "reagent",
)


def smiles_hash(smiles: str) -> str:
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()


def split_components(smiles_text: str) -> List[str]:
    return [part.strip() for part in str(smiles_text).split(".") if part.strip()]


def _pick_existing_column(columns: Iterable[str], candidates: Iterable[str]) -> str:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    return ""


def _normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _pick_column_alias(columns: Iterable[str], candidates: Iterable[str]) -> str:
    exact = _pick_existing_column(columns, candidates)
    if exact:
        return exact
    normalized = {_normalize_column_name(column): column for column in columns}
    for candidate in candidates:
        column = normalized.get(_normalize_column_name(candidate))
        if column:
            return column
    return ""


def split_train_val(df: pd.DataFrame, val_ratio: float, seed: int):
    if val_ratio <= 0 or len(df) < 2:
        return df.reset_index(drop=True), df.iloc[0:0].reset_index(drop=True)
    train, val = train_test_split(df, test_size=val_ratio, random_state=seed, shuffle=True)
    return train.reset_index(drop=True), val.reset_index(drop=True)


def split_train_val_test(df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int):
    train_val, test = train_test_split(df, test_size=test_ratio, random_state=seed, shuffle=True)
    adjusted_val_ratio = val_ratio / max(1e-12, 1.0 - test_ratio)
    train, val = train_test_split(train_val, test_size=adjusted_val_ratio, random_state=seed, shuffle=True)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def split_train_val_test_by_group(
    df: pd.DataFrame,
    group_column: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
):
    groups = sorted(df[group_column].dropna().astype(str).unique().tolist())
    if len(groups) < 2:
        return split_train_val_test(df, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    if test_ratio > 0:
        train_val_groups, test_groups = train_test_split(
            groups,
            test_size=test_ratio,
            random_state=seed,
            shuffle=True,
        )
    else:
        train_val_groups, test_groups = groups, []

    if val_ratio > 0 and len(train_val_groups) >= 2:
        adjusted_val_ratio = val_ratio / max(1e-12, 1.0 - test_ratio)
        train_groups, val_groups = train_test_split(
            train_val_groups,
            test_size=adjusted_val_ratio,
            random_state=seed,
            shuffle=True,
        )
    else:
        train_groups, val_groups = train_val_groups, []

    group_values = df[group_column].fillna("").astype(str)
    train = df[group_values.isin(set(train_groups))]
    val = df[group_values.isin(set(val_groups))]
    test = df[group_values.isin(set(test_groups))]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def safe_csv_value(value: object) -> object:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def collect_smiles(rows: Iterable[pd.Series]) -> List[str]:
    smiles_set = set()
    for row in rows:
        smiles_set.update(split_components(row["reactant_smiles"]))
        smiles_set.update(split_components(row["product_smiles"]))
        smiles_set.update(split_components(row.get("template_smiles", "")))
    return sorted(smiles_set)


def build_molecule_store(smiles_list: List[str]) -> Tuple[Dict[str, Dict], List[str]]:
    store = {}
    failed = []
    for smiles in tqdm(smiles_list, desc="build molecule store", leave=False):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failed.append(smiles)
            continue
        try:
            mol_dict = mol_to_data_pretrain(mol, smiles)
        except Exception:
            mol_dict = None
        if mol_dict is None:
            failed.append(smiles)
            continue
        store[smiles_hash(smiles)] = {"smiles": smiles, "mol_dict": mol_dict}
    return store, failed


def write_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def split_arg(value: str | Sequence[str] | None) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def read_table(path: str, sheet_name: str | int | None = 0) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    raise ValueError(f"Unsupported selectivity table extension: {path}")


def split_reaction_with_agents(reaction_smiles: object) -> Tuple[str, str, str]:
    text = str(reaction_smiles).strip()
    if ">>" in text:
        reactants, products = text.split(">>", 1)
        return reactants.strip(), products.strip(), ""
    parts = text.split(">")
    if len(parts) == 3:
        reactants, agents, products = parts
        return reactants.strip(), products.strip(), agents.strip()
    raise ValueError(f"Reaction SMILES does not contain '>>' or reactants>agents>products: {reaction_smiles}")


def pick_columns(columns: Iterable[str], explicit: str | Sequence[str] | None, candidates: Sequence[str]) -> List[str]:
    explicit_columns = split_arg(explicit)
    if explicit_columns:
        missing = [column for column in explicit_columns if column not in columns]
        if missing:
            raise ValueError(f"Requested column(s) not found: {missing}")
        return explicit_columns

    normalized_candidates = {_normalize_column_name(candidate) for candidate in candidates}
    out = []
    for column in columns:
        if _normalize_column_name(column) in normalized_candidates:
            out.append(column)
    return out


def join_smiles_columns(row: pd.Series, columns: Iterable[str]) -> str:
    parts = []
    for column in columns:
        value = safe_csv_value(row.get(column, ""))
        if str(value).strip():
            parts.extend(split_components(str(value)))
    return ".".join(dict.fromkeys(parts))


def infer_target_mode(target_column: str) -> str:
    normalized = _normalize_column_name(target_column)
    raw_targets = {
        "ddg",
        "deltadeltag",
        "deltadeltagkcalmol",
        "delta_delta_g",
        "dg",
        "deltag",
        "deltagkcalmol",
        "delta_g",
        "gibbsfreeenergy",
        "freeenergy",
        "freeenergybarrier",
        "barrier",
        "barrierkcalmol",
    }
    if normalized in raw_targets:
        return "raw"
    return "ee"


def ee_to_ddg_kcal_mol(ee_value: float, temperature_k: float = 298.15) -> float:
    ee_fraction = float(ee_value)
    if abs(ee_fraction) > 1.0:
        ee_fraction = ee_fraction / 100.0
    sign = -1.0 if ee_fraction < 0 else 1.0
    ee_abs = min(abs(ee_fraction), 0.999999)
    er = (1.0 + ee_abs) / max(1.0 - ee_abs, 1e-12)
    return sign * R_KCAL_MOL_K * float(temperature_k) * math.log(er)


def convert_target(value: object, mode: str, target_column: str, temperature_k: float) -> float:
    numeric = float(pd.to_numeric(value, errors="coerce"))
    if math.isnan(numeric):
        return float("nan")
    resolved_mode = infer_target_mode(target_column) if mode == "auto" else mode
    if resolved_mode == "raw":
        return numeric
    if resolved_mode == "ee_percent":
        return numeric
    if resolved_mode == "ee":
        return numeric * 100.0 if abs(numeric) <= 1.0 else numeric
    if resolved_mode == "ee_abs":
        ee_percent = numeric * 100.0 if abs(numeric) <= 1.0 else numeric
        return abs(ee_percent)
    if resolved_mode == "ee_to_ddg":
        return ee_to_ddg_kcal_mol(numeric, temperature_k=temperature_k)
    raise ValueError(f"Unsupported target_mode: {mode}")


def target_unit_for_mode(mode: str, target_column: str) -> str:
    resolved_mode = infer_target_mode(target_column) if mode == "auto" else mode
    if resolved_mode in {"ee", "ee_percent", "ee_abs"}:
        return "ee_percent"
    if resolved_mode == "ee_to_ddg":
        return "kcal_mol"
    return "raw"


def load_selectivity_table(
    table_path: str,
    target_column: str = "",
    reaction_column: str = "",
    reactant_columns: str | Sequence[str] | None = None,
    product_column: str = "",
    aux_columns: str | Sequence[str] | None = None,
    target_mode: str = "ee",
    temperature_k: float = 298.15,
    sheet_name: str | int | None = 0,
    source_name: str = "",
) -> pd.DataFrame:
    df = read_table(table_path, sheet_name=sheet_name)
    if not target_column:
        target_column = _pick_column_alias(df.columns, TARGET_CANDIDATES)
    if not target_column or target_column not in df.columns:
        raise ValueError(f"Could not find selectivity target column in {table_path}. Use --target_column.")

    if not reaction_column:
        reaction_column = _pick_column_alias(df.columns, REACTION_CANDIDATES)
    if reaction_column and reaction_column not in df.columns:
        raise ValueError(f"Requested reaction column not found: {reaction_column}")

    reactant_columns_list = pick_columns(df.columns, reactant_columns, REACTANT_CANDIDATES)
    if not product_column:
        product_column = _pick_column_alias(df.columns, PRODUCT_CANDIDATES)
    if product_column and product_column not in df.columns:
        raise ValueError(f"Requested product column not found: {product_column}")

    aux_columns_list = [
        column
        for column in pick_columns(df.columns, aux_columns, AUX_CANDIDATES)
        if column not in {target_column, reaction_column, product_column}
    ]

    if not reaction_column and (not reactant_columns_list or not product_column):
        raise ValueError(
            f"{table_path} requires a reaction SMILES column, or reactant_columns plus product_column."
        )

    rows = []
    for _, row in df.iterrows():
        try:
            agents = ""
            if reaction_column:
                reactants, products, agents = split_reaction_with_agents(row[reaction_column])
            else:
                reactants = join_smiles_columns(row, reactant_columns_list)
                products = str(safe_csv_value(row.get(product_column, ""))).strip()
        except ValueError:
            continue
        template_smiles = join_smiles_columns(row, aux_columns_list)
        if not template_smiles and agents:
            template_smiles = agents
        target = convert_target(
            row[target_column],
            mode=target_mode,
            target_column=target_column,
            temperature_k=temperature_k,
        )
        if not reactants or not products or math.isnan(target):
            continue
        row_out = {
            "reactant_smiles": reactants,
            "product_smiles": products,
            "reaction_smiles": f"{reactants}>>{products}",
            "selectivity": target,
            "source": source_name or os.path.splitext(os.path.basename(table_path))[0],
            "template_smiles": template_smiles,
            "target_column": target_column,
            "target_mode": target_mode,
            "target_unit": target_unit_for_mode(target_mode, target_column),
            "target_raw": safe_csv_value(row[target_column]),
        }
        for column, value in row.items():
            if column not in row_out:
                row_out[column] = safe_csv_value(value)
        rows.append(row_out)
    out = pd.DataFrame(rows)
    out["selectivity"] = pd.to_numeric(out["selectivity"], errors="coerce")
    return out.dropna(subset=["selectivity"]).reset_index(drop=True)


def prepare_selectivity_split(df: pd.DataFrame, valid_hashes: set[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    failed_rows = []
    for _, row in df.iterrows():
        reactants = split_components(row["reactant_smiles"])
        products = split_components(row["product_smiles"])
        aux = split_components(row.get("template_smiles", ""))
        reactant_hashes = [smiles_hash(smiles) for smiles in reactants]
        product_hashes = [smiles_hash(smiles) for smiles in products]
        aux_hashes = [smiles_hash(smiles) for smiles in aux]
        if not all(h in valid_hashes for h in reactant_hashes + product_hashes + aux_hashes):
            failed_rows.append(row.to_dict())
            continue
        row_out = {
            "reaction_smiles": row["reaction_smiles"],
            "reactant_smiles": row["reactant_smiles"],
            "product_smiles": row["product_smiles"],
            "reactant_hashes": json.dumps(reactant_hashes),
            "product_hashes": json.dumps(product_hashes),
            "aux_smiles": json.dumps(aux),
            "aux_hashes": json.dumps(aux_hashes),
            "selectivity": float(row["selectivity"]),
            "source": row.get("source", "selectivity"),
            "template_smiles": row.get("template_smiles", ""),
            "target_unit": row.get("target_unit", ""),
            "target_mode": row.get("target_mode", ""),
        }
        for column, value in row.items():
            if column not in row_out:
                row_out[column] = safe_csv_value(value)
        rows.append(row_out)
    return pd.DataFrame(rows), pd.DataFrame(failed_rows)


def split_train_val_test_by_split_column(df: pd.DataFrame, split_column: str, val_ratio: float, seed: int):
    values = df[split_column].fillna("").astype(str).str.lower().str.strip()
    train_pool = df[values.isin({"train", "training"})].reset_index(drop=True)
    val_df = df[values.isin({"val", "valid", "validation"})].reset_index(drop=True)
    test_df = df[values.isin({"test", "testing"})].reset_index(drop=True)
    unknown_values = sorted(set(values.unique()) - {"train", "training", "val", "valid", "validation", "test", "testing"})
    if unknown_values:
        raise ValueError(f"Unsupported split values in {split_column}: {unknown_values}")
    if train_pool.empty or test_df.empty:
        raise ValueError(f"{split_column} must provide at least one train row and one test row.")
    if val_df.empty:
        train_df, val_df = split_train_val(train_pool, val_ratio=val_ratio, seed=seed)
    else:
        train_df = train_pool
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def write_selectivity_processed(
    dataset_name: str,
    raw: pd.DataFrame,
    output_dir: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    source_table: str,
    group_split_column: str = "",
    split_column: str = "",
) -> Dict:
    if split_column:
        train_df, val_df, test_df = split_train_val_test_by_split_column(
            raw,
            split_column=split_column,
            val_ratio=val_ratio,
            seed=seed,
        )
        split_strategy = f"predefined_{split_column}"
    elif group_split_column:
        train_df, val_df, test_df = split_train_val_test_by_group(
            raw,
            group_column=group_split_column,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        split_strategy = f"group_by_{group_split_column}"
    else:
        train_df, val_df, test_df = split_train_val_test(raw, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
        split_strategy = "random"

    all_smiles = sorted(
        set(collect_smiles((row for _, row in train_df.iterrows())))
        | set(collect_smiles((row for _, row in val_df.iterrows())))
        | set(collect_smiles((row for _, row in test_df.iterrows())))
    )
    molecule_store, failed_smiles = build_molecule_store(all_smiles)
    valid_hashes = set(molecule_store)

    train_keep, train_bad = prepare_selectivity_split(train_df, valid_hashes)
    val_keep, val_bad = prepare_selectivity_split(val_df, valid_hashes)
    test_keep, test_bad = prepare_selectivity_split(test_df, valid_hashes)

    os.makedirs(output_dir, exist_ok=True)
    write_csv(train_keep, os.path.join(output_dir, "train_split.csv"))
    write_csv(val_keep, os.path.join(output_dir, "val_split.csv"))
    write_csv(test_keep, os.path.join(output_dir, "test_split.csv"))
    write_csv(train_bad, os.path.join(output_dir, "train_failed_rows.csv"))
    write_csv(val_bad, os.path.join(output_dir, "val_failed_rows.csv"))
    write_csv(test_bad, os.path.join(output_dir, "test_failed_rows.csv"))
    pd.DataFrame({"smiles": all_smiles}).to_csv(os.path.join(output_dir, "unique_smiles_all.csv"), index=False)
    pd.DataFrame({"smiles_hash": list(molecule_store.keys()), "smiles": [v["smiles"] for v in molecule_store.values()]}).to_csv(
        os.path.join(output_dir, "unique_smiles_stored.csv"),
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )
    with open(os.path.join(output_dir, "molecule_store.pkl"), "wb") as f:
        pickle.dump(molecule_store, f)

    stats = {
        "source_mode": "selectivity_regression",
        "dataset_name": dataset_name,
        "source_table": source_table,
        "input_rows": int(len(raw)),
        "train_rows": int(len(train_keep)),
        "val_rows": int(len(val_keep)),
        "test_rows": int(len(test_keep)),
        "failed_train_rows": int(len(train_bad)),
        "failed_val_rows": int(len(val_bad)),
        "failed_test_rows": int(len(test_bad)),
        "unique_smiles": int(len(all_smiles)),
        "stored_molecules": int(len(molecule_store)),
        "failed_molecules": int(len(failed_smiles)),
        "split_strategy": split_strategy,
    }
    with open(os.path.join(output_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_mode": "selectivity_regression",
                "dataset_name": dataset_name,
                "source_table": source_table,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "seed": seed,
                "split_strategy": split_strategy,
                "split_column": split_column,
                "processor": "hypermol.data.process_selectivity",
                "target_column": str(raw["target_column"].iloc[0]) if "target_column" in raw.columns and len(raw) else "",
                "target_mode": str(raw["target_mode"].iloc[0]) if "target_mode" in raw.columns and len(raw) else "",
                "target_unit": str(raw["target_unit"].iloc[0]) if "target_unit" in raw.columns and len(raw) else "",
                "aux_smiles_source": "template_smiles/aux columns/reaction agents",
                "reaction_smiles_source": "reaction_smiles or role-separated reactant/product columns",
                "atom_mapping": "not_required",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return stats


def process_selectivity_table(
    table_path: str,
    output_dir: str,
    dataset_name: str = "",
    target_column: str = "",
    reaction_column: str = "",
    reactant_columns: str = "",
    product_column: str = "",
    aux_columns: str = "",
    target_mode: str = "ee",
    temperature_k: float = 298.15,
    val_ratio: float = 0.1,
    test_ratio: float = 0.3,
    seed: int = 42,
    limit_rows: int = 0,
    group_split_column: str = "",
    split_column: str = "",
    sheet_name: str | int | None = 0,
) -> Dict:
    dataset_name = dataset_name or os.path.splitext(os.path.basename(table_path))[0].lower()
    raw = load_selectivity_table(
        table_path,
        target_column=target_column,
        reaction_column=reaction_column,
        reactant_columns=reactant_columns,
        product_column=product_column,
        aux_columns=aux_columns,
        target_mode=target_mode,
        temperature_k=temperature_k,
        sheet_name=sheet_name,
        source_name=dataset_name,
    )
    if limit_rows > 0:
        raw = raw.head(limit_rows).reset_index(drop=True)
    if group_split_column and group_split_column not in raw.columns:
        raise ValueError(f"group_split_column '{group_split_column}' not found after loading {table_path}")
    if split_column and split_column not in raw.columns:
        raise ValueError(f"split_column '{split_column}' not found after loading {table_path}")
    return write_selectivity_processed(
        dataset_name=dataset_name,
        raw=raw,
        output_dir=output_dir,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        source_table=table_path,
        group_split_column=group_split_column,
        split_column=split_column,
    )


def discover_tables(raw_root: str) -> List[str]:
    paths = []
    for name in sorted(os.listdir(raw_root)):
        path = os.path.join(raw_root, name)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() in TABLE_EXTENSIONS:
            paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", default="", help="A single CSV/TSV/XLSX selectivity table.")
    parser.add_argument("--raw_root", default="", help="Directory containing one or more selectivity tables.")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--dataset_name", default="")
    parser.add_argument("--target_column", default="")
    parser.add_argument("--reaction_column", default="")
    parser.add_argument("--reactant_columns", default="", help="Comma-separated reactant SMILES columns.")
    parser.add_argument("--product_column", default="")
    parser.add_argument("--aux_columns", default="", help="Comma-separated catalyst/additive/condition SMILES columns.")
    parser.add_argument(
        "--target_mode",
        choices=("raw", "ee", "ee_percent", "ee_abs", "ee_to_ddg", "auto"),
        default="ee",
        help="Target conversion mode (use raw for free-energy barriers in kcal/mol).",
    )
    parser.add_argument("--temperature_k", type=float, default=298.15)
    parser.add_argument("--sheet_name", default="0")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_rows", type=int, default=0)
    parser.add_argument("--group_split_column", default="")
    parser.add_argument("--split_column", default="", help="Column containing train/val/test split labels.")
    args = parser.parse_args()

    if not args.input_path and not args.raw_root:
        raise ValueError("Use --input_path for one table or --raw_root for a directory.")

    sheet_name: str | int | None = args.sheet_name
    if str(sheet_name).strip().isdigit():
        sheet_name = int(sheet_name)

    if args.input_path:
        tables = [args.input_path]
    else:
        tables = discover_tables(args.raw_root)
    summaries = {}
    for table_path in tables:
        name = args.dataset_name or os.path.splitext(os.path.basename(table_path))[0].lower()
        output_dir = args.output_root if args.input_path else os.path.join(args.output_root, name)
        stats = process_selectivity_table(
            table_path=table_path,
            output_dir=output_dir,
            dataset_name=name,
            target_column=args.target_column,
            reaction_column=args.reaction_column,
            reactant_columns=args.reactant_columns,
            product_column=args.product_column,
            aux_columns=args.aux_columns,
            target_mode=args.target_mode,
            temperature_k=args.temperature_k,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            limit_rows=args.limit_rows,
            group_split_column=args.group_split_column,
            split_column=args.split_column,
            sheet_name=sheet_name,
        )
        summaries[name] = stats

    os.makedirs(args.output_root, exist_ok=True)
    with open(os.path.join(args.output_root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print({"processed": len(summaries), "output_root": args.output_root, "datasets": list(summaries)})


if __name__ == "__main__":
    main()
