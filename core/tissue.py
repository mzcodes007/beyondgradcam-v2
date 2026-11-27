"""Tissue-class constants and plain-language descriptions (used by UI teaching mode too)."""
from __future__ import annotations

CLASSES: list[str] = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)
TUM = IDX["TUM"]
STR = IDX["STR"]
LYM = IDX["LYM"]
DEB = IDX["DEB"]
BACK = IDX["BACK"]
MUC = IDX["MUC"]

NAMES: dict[str, str] = {
    "ADI": "Adipose tissue",
    "BACK": "Background",
    "DEB": "Debris / necrosis",
    "LYM": "Lymphocytes",
    "MUC": "Mucus",
    "MUS": "Smooth muscle",
    "NORM": "Normal colonic mucosa",
    "STR": "Cancer-associated stroma",
    "TUM": "Colorectal adenocarcinoma epithelium",
}

TEACHING: dict[str, str] = {
    "ADI": "Large empty-looking fat cells with thin membranes; normal in the submucosa and beyond.",
    "BACK": "Glass slide with no tissue. Ignored for every biomarker.",
    "DEB": "Necrotic debris: pink amorphous material with nuclear fragments, common inside tumors.",
    "LYM": "Dense small round blue nuclei. Near tumor these are tumor-infiltrating lymphocytes (TILs), "
           "generally a favourable sign.",
    "MUC": "Pale blue-grey mucin; abundant in mucinous adenocarcinoma.",
    "MUS": "Pink spindle cells in bundles (muscularis propria).",
    "NORM": "Regular test-tube-shaped crypts with goblet cells and basal nuclei.",
    "STR": "Desmoplastic stroma around tumor. A high tumor-stroma ratio is linked to worse prognosis.",
    "TUM": "Irregular, crowded glands with enlarged, stratified nuclei: the diagnostic evidence for cancer.",
}
