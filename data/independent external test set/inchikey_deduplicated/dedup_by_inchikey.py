# -*- coding: utf-8 -*-
"""Rebuild InChIKey-deduplicated independent test subsets.

Pipeline:
  1. Restore atomic-number brackets in SMILES:
       [#6] -> C, [#7] -> N, [#8] -> O, [#16] -> S
  2. Compute RDKit InChIKey
  3. Drop rows whose InChIKey is in train OR validation
  4. Drop within-test InChIKey duplicates

Writes class/pathway/superclass CSVs next to this script with columns:
  smiles | reformatted smiles | <label>

    python "data/independent external test set/inchikey_deduplicated/dedup_by_inchikey.py"
"""
import os
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.dirname(HERE)
DATA = os.path.dirname(EXT)

SUBSETS = [
    ("class_subset.csv", "smiles", "class"),
    ("pathway_subset.csv", "smiles", "pathway"),
    ("superclass_subset.csv", "smiles", "superclass"),
]

REFORMATTED_COL = "reformatted smiles"


def restore_co(smiles):
    """Replace atomic-number bracket atoms with organic-subset symbols."""
    if not isinstance(smiles, str):
        return ""
    # Replace multi-digit atomic numbers first.
    return (
        smiles.replace("[#16]", "S")
        .replace("[#6]", "C")
        .replace("[#7]", "N")
        .replace("[#8]", "O")
    )


def inchikey(smiles):
    smi = restore_co(smiles)
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:
        return None
    return key or None


def main():
    train = pd.read_csv(os.path.join(DATA, "train_data.csv"))
    val = pd.read_csv(os.path.join(DATA, "validation_data.csv"))
    ref = {
        k
        for k in (inchikey(s) for s in pd.concat([train["index"], val["index"]], ignore_index=True))
        if k
    }
    print("ref InChIKeys (train∪val): %d" % len(ref))

    frames = []
    for name, smi_col, label_col in SUBSETS:
        df = pd.read_csv(os.path.join(EXT, name))
        part = df[[smi_col, label_col]].copy()
        part = part.rename(columns={smi_col: "smiles", label_col: "label"})
        part[REFORMATTED_COL] = [restore_co(s) for s in part["smiles"]]
        part["source_file"] = name
        part["label_column"] = label_col
        part["row_in_subset"] = range(len(part))
        part["inchikey"] = [inchikey(s) for s in part["smiles"]]
        frames.append(part)
        n_hash = int(part["smiles"].astype(str).str.contains(r"\[#\d+\]", regex=True).sum())
        print("%s: loaded %d (with [#Z]: %d)" % (name, len(part), n_hash))

    all_df = pd.concat(frames, ignore_index=True)
    n0 = len(all_df)

    parse_ok = all_df["inchikey"].notna()
    hit_ref = all_df["inchikey"].isin(ref)
    # Keep first occurrence of each InChIKey across the combined independent set.
    within_dup = parse_ok & all_df["inchikey"].duplicated(keep="first")
    keep = parse_ok & ~hit_ref & ~within_dup
    all_df["keep"] = keep

    print(
        "parse_fail=%d  hit_train|val=%d  within_dup_drop=%d  kept=%d / %d"
        % (
            int((~parse_ok).sum()),
            int((parse_ok & hit_ref).sum()),
            int((parse_ok & ~hit_ref & within_dup).sum()),
            int(keep.sum()),
            n0,
        )
    )

    total = 0
    for name, smi_col, label_col in SUBSETS:
        sub = all_df[(all_df["source_file"] == name) & all_df["keep"]].copy()
        out = pd.DataFrame(
            {
                "smiles": sub["smiles"].values,
                REFORMATTED_COL: sub[REFORMATTED_COL].values,
                label_col: sub["label"].values,
            }
        )
        out_path = os.path.join(HERE, name)
        out.to_csv(out_path, index=False)
        n_in = int((all_df["source_file"] == name).sum())
        print("%s: %d -> %d" % (name, n_in, len(out)))
        total += len(out)

    print("total: %d" % total)


if __name__ == "__main__":
    main()
