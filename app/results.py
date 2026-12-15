"""The experiment-results bundle shown on the Results tab (no torch needed, so the static-site build can use it)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEADERBOARD = [  # Gehring et al. (2026), Table 2 — official test set: (team, Spearman, Acc@SD, published average, type)
    ("SRCB", 0.856, 0.933, 0.895, "LLM"), ("UAlberta", 0.840, 0.925, 0.882, "LLM + encoder"),
    ("Team p1", 0.838, 0.924, 0.881, "LLM"), ("COGNAC", 0.835, 0.884, 0.859, "LLM"),
    ("Sabanci_group4", 0.805, 0.900, 0.853, "LLM"), ("CiNet_Handai_Kyodai", 0.792, 0.901, 0.847, "LLM + encoder"),
    ("ChulaNLP", 0.719, 0.829, 0.774, "LLM"), ("JCT 2026", 0.712, 0.820, 0.766, "LLM + encoder"),
    ("NCL-UoR", 0.731, 0.794, 0.762, "LLM"), ("SwanNLP", 0.723, 0.797, 0.760, "LLM"),
    ("CUCLASIC", 0.727, 0.768, 0.747, "LLM"), ("ConText", 0.698, 0.776, 0.736, "encoder"),
    ("Guys_LLM", 0.679, 0.788, 0.734, "encoder"), ("SU NLP 29", 0.682, 0.784, 0.733, "encoder"),
]


def read_csv(path):
    return pd.read_csv(path).replace({np.nan: None}).to_dict(orient="records") if path.exists() else []


def results_payload():
    tables_path = ROOT / "report" / "figures" / "tables.json"
    selection = ROOT / "artifacts" / "selection.json"
    return {
        "arms": read_csv(ROOT / "artifacts_ablation" / "comparison_arms.csv"),
        "runs": read_csv(ROOT / "artifacts_ablation" / "comparison_runs.csv"),
        "contrasts": read_csv(ROOT / "artifacts_ablation" / "comparison_contrasts.csv"),
        "history": read_csv(ROOT / "artifacts_ablation" / "comparison_history.csv"),
        "test": (read_csv(ROOT / "artifacts" / "final_test_results.csv") or [None])[0],
        "selection": json.loads(selection.read_text()) if selection.exists() else None,
        "tables": json.loads(tables_path.read_text()) if tables_path.exists() else None,
        "leaderboard": [
            {"team": team, "spearman": rho, "acc_sd": acc, "official_average": avg, "kind": kind}
            for team, rho, acc, avg, kind in LEADERBOARD
        ],
        "reference": {"human": 0.864, "gpt4o_zero_shot": 0.756},
    }
