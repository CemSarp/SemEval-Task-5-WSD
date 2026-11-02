"""Rebuild the report figures and summary tables from the saved run artifacts.

Reads only what the notebooks already wrote (CSVs, prediction files, checkpoint metadata);
nothing is retrained and no new test-set predictions are made.

    python scripts/make_report_figures.py            # writes report/figures/*.png and report/figures/tables.json
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA, MAIN, ABL = ROOT / "data", ROOT / "artifacts", ROOT / "artifacts_ablation"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical slots (blue, orange, aqua, yellow, magenta) and text tokens.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
# Colour carries the intermediate stage; line style / position carries pooling.
STAGE_COLOR = {"none": BLUE, "semcor": ORANGE}
POOL_STYLE = {"cls": (0, (4, 2)), "quad": "solid"}
ARM_LABEL = {
    "cls_none": "CLS, no intermediate",
    "cls_semcor": "CLS + SemCor",
    "quad_none": "QuadPool, no intermediate",
    "quad_semcor": "QuadPool + SemCor",
}
ARMS = list(ARM_LABEL)
SEEDS = (42, 43, 44)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- data helpers
def load_split(name):
    """Same row order and grouping keys as the notebook's prepare_ambistory()."""
    with open(DATA / f"{name}.json", encoding="utf-8") as file:
        raw = json.load(file)
    df = pd.DataFrame([{**sample, "id": key} for key, sample in raw.items()])
    for column in ("precontext", "sentence", "ending", "example_sentence"):
        df[column] = df[column].fillna("").astype(str).str.strip()
    df["story_type"] = np.where(df["ending"].eq(""), "open-ended", "ended")
    df["story"] = (df["precontext"] + " " + df["sentence"] + " " + df["ending"]).str.strip()
    df["setup_id"] = pd.factorize(df["precontext"] + "||" + df["homonym"])[0]
    df["story_id"] = pd.factorize(df["story"])[0]
    return df


def read_predictions(path):
    with open(path, encoding="utf-8") as file:
        return {row["id"]: row["prediction"] for row in map(json.loads, file)}


def acc_at_sd(pred, gold, sd):
    return float(np.mean(np.abs(pred - gold) < np.maximum(sd, 1.0)))


def to_classes(values):
    return np.clip(np.round(values), 1, 5).astype(int)


def classification(pred, gold):
    p, g = to_classes(pred), to_classes(gold)
    return {
        "f1_macro": f1_score(g, p, average="macro", zero_division=0),
        "precision_macro": precision_score(g, p, average="macro", zero_division=0),
        "recall_macro": recall_score(g, p, average="macro", zero_division=0),
    }


def full_metrics(pred, df):
    gold, sd = df["average"].to_numpy(float), df["stdev"].to_numpy(float)
    rho = float(spearmanr(pred, gold)[0])
    acc = acc_at_sd(pred, gold, sd)
    return {
        "spearman": rho,
        "acc_sd": acc,
        "official_average": (rho + acc) / 2,
        "mse": float(np.mean((pred - gold) ** 2)),
        "mae": float(np.mean(np.abs(pred - gold))),
        **classification(pred, gold),
    }


def calibrate_setup_means(predictions, setup_ids):
    """The notebook's label-free calibration: every setup is shifted to the global prediction mean."""
    predictions = np.clip(np.asarray(predictions, dtype=float), 1.0, 5.0)
    _, inverse = np.unique(setup_ids, return_inverse=True)
    setup_means = np.bincount(inverse, weights=predictions) / np.bincount(inverse)
    return np.clip(predictions - setup_means[inverse] + predictions.mean(), 1.0, 5.0)


def checkpoint_payload(path):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload["tensors"], json.loads(payload["meta_json"])


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


dev, test = load_split("dev"), load_split("test")
runs = pd.read_csv(ABL / "comparison_runs.csv")
arms = pd.read_csv(ABL / "comparison_arms.csv").set_index("arm")
contrasts = pd.read_csv(ABL / "comparison_contrasts.csv")
history = pd.read_csv(ABL / "comparison_history.csv")
history["arm"] = history["run"].str.rsplit("_s", n=1).str[0]

dev_selected = dev["id"].map(read_predictions(ABL / "dev_predictions.jsonl")).to_numpy(float)
test_final = test["id"].map(read_predictions(MAIN / "final_test_predictions.jsonl")).to_numpy(float)

# Seed-averaged dev predictions per arm from the stage-2 checkpoints, built like the notebook's
# diagnostics (§9): average the raw EMA scores over seeds, then calibrate once.
ARM_DEV = {}
for arm in ARMS:
    raw = np.mean([checkpoint_payload(ABL / f"stage2_{arm}_s{seed}.pt")[0]["raw_predictions"].numpy() for seed in SEEDS], axis=0)
    ARM_DEV[arm] = {"raw": np.clip(raw, 1.0, 5.0), "calibrated": calibrate_setup_means(raw, dev["setup_id"].to_numpy())}
assert np.allclose(ARM_DEV["quad_semcor"]["calibrated"], dev_selected, atol=1e-3), "dev_predictions.jsonl mismatch"

STAGE1 = {p: pd.DataFrame(checkpoint_payload(ABL / f"stage1_semcor_{p}_s42.pt")[1]["history"]) for p in ("cls", "quad")}


# ---------------------------------------------------------------- figure 1: pipeline
def pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, title, lines, face, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    linewidth=1.1, edgecolor=edge, facecolor=face))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.6, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 7.3, "\n".join(lines), ha="center", va="top", fontsize=7.2, color=INK_2,
                linespacing=1.35)

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=0, shrinkB=0))

    blue_face, orange_face, grey_face = "#eaf2fc", "#fdeee7", "#f3f2ef"
    box(1, 15, 21, 19, "Stage 1: SemCor", ["gloss ranking on 12k", "SemCor 3.0 stories,", "4 WordNet glosses each,",
                                             "listwise CE + BCE"], orange_face, ORANGE)
    box(27, 15, 22, 19, "Stage 2: AmbiStory", ["DeBERTa-v3-large + LoRA,", "narrative markers,",
                                                 "QuadPool head; Smooth L1", "+ ranking + centred loss"], blue_face, BLUE)
    box(54, 15, 20, 19, "Selection on dev", ["2x2 arms x 3 seeds,", "setup-mean calibration,", "paired bootstrap,",
                                               "lock selection.json"], grey_face, MUTED)
    box(79, 15, 20, 19, "Refit + one test", ["retrain winner on", "train+dev (11 epochs),", "score the 930 test",
                                               "rows exactly once"], grey_face, MUTED)
    for x0, x1 in ((22.8, 26.2), (49.8, 53.2), (74.8, 78.2)):
        arrow(x0, x1, 24.5)
    ax.text(50, 9.2, "Input pair:  [CLS] [PRE] precontext … the [HOM] homonym [HOM] … [END] ending [SEP]"
            "  homonym: gloss. Example: … [SEP]", ha="center", fontsize=7.4, color=INK, family="Menlo")
    ax.text(50, 3.4, "QuadPool head:  concat( h[CLS], h[PRE], mean h[HOM], h[END] ) → LayerNorm → 256-unit GELU MLP"
            " → rating (clipped to 1–5)", ha="center", fontsize=7.4, color=INK_2)
    save(fig, "fig1_pipeline.png")


# ---------------------------------------------------------------- figure 2: 2x2 ablation
def ablation_figure():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})

    positions = {"cls_none": 0.0, "cls_semcor": 0.34, "quad_none": 1.0, "quad_semcor": 1.34}
    for arm, x in positions.items():
        intermediate = arm.split("_")[1]
        values = runs.loc[runs["arm"] == arm, "official_average"].to_numpy()
        mean = values.mean()
        ax_a.bar(x, mean - 0.70, bottom=0.70, width=0.28, color=STAGE_COLOR[intermediate], alpha=0.9, zorder=2)
        ax_a.scatter(np.full(len(values), x), values, s=16, color="white", edgecolor=INK, linewidth=0.8, zorder=3)
        ax_a.text(x, mean + 0.012, f"{mean:.3f}", ha="center", va="bottom", fontsize=7.6, color=INK)
    ax_a.set_xticks([0.17, 1.17], ["CLS pooling", "QuadPool"])
    ax_a.set_ylim(0.70, 0.84)
    ax_a.set_ylabel("Dev official average (calibrated)")
    ax_a.set_title("(a) Score per arm (bars = seed mean, dots = seeds)", loc="left")
    ax_a.grid(axis="x", visible=False)
    ax_a.legend(handles=[Line2D([], [], color=BLUE, lw=6, label="no intermediate"),
                         Line2D([], [], color=ORANGE, lw=6, label="+ SemCor stage 1")],
                loc="upper left", ncols=1)

    labels = {
        "cls_semcor - cls_none": "SemCor effect, CLS",
        "quad_semcor - quad_none": "SemCor effect, QuadPool",
        "quad_none - cls_none": "QuadPool effect, no intermediate",
        "quad_semcor - cls_semcor": "QuadPool effect, with SemCor",
    }
    rows = contrasts.set_index("contrast").loc[list(labels)]
    y = np.arange(len(rows))[::-1]
    for yi, (name, row) in zip(y, rows.iterrows()):
        color = ORANGE if name.endswith("_none") and "semcor" in name.split(" - ")[0] else AQUA
        lo, hi, mid = row["official_average_ci_low"], row["official_average_ci_high"], row["official_average_delta"]
        ax_b.plot([lo, hi], [yi, yi], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax_b.scatter([mid], [yi], s=34, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax_b.text(hi + 0.003, yi, f"{mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=7.4, color=INK_2)
    ax_b.axvline(0, color=INK_2, lw=1)
    ax_b.set_yticks(y, list(labels.values()))
    ax_b.set_xlim(-0.012, 0.115)
    ax_b.set_xlabel("Change in dev official average (95% setup-bootstrap CI)")
    ax_b.set_title("(b) Paired contrasts", loc="left")
    ax_b.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig2_ablation.png")


# ---------------------------------------------------------------- figure 3: learning curves
def curves_figure():
    fig = plt.figure(figsize=(7.2, 2.75))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.38)
    ax = fig.add_subplot(grid[0])
    for arm in ARMS:
        pooling, intermediate = arm.split("_")
        per_epoch = history[(history["arm"] == arm) & (history["epoch"] > 0)].groupby("epoch")["official_average"]
        mean, low, high = per_epoch.mean(), per_epoch.min(), per_epoch.max()
        color = STAGE_COLOR[intermediate]
        ax.fill_between(mean.index, low, high, color=color, alpha=0.10, linewidth=0)
        ax.plot(mean.index, mean.values, color=color, lw=1.8, linestyle=POOL_STYLE[pooling], label=ARM_LABEL[arm])
    ax.set_xlim(1, 20)
    ax.set_ylim(0.25, 0.84)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("AmbiStory epoch")
    ax.set_ylabel("Dev official average")
    ax.set_title("(a) Stage 2, mean of 3 seeds", loc="left")
    ax.legend(loc="lower right", fontsize=7)

    for index, (column, title, ylim) in enumerate((
        ("semcor_acc", "(b) SemCor accuracy", (0.2, 0.85)),
        ("zero_shot_spearman", "(c) Zero-shot dev ρ", (-0.05, 0.6)),
    )):
        ax_s = fig.add_subplot(grid[index + 1])
        for pooling in ("cls", "quad"):
            frame = STAGE1[pooling]
            ax_s.plot(frame["update"], frame[column], color=ORANGE, lw=1.8, linestyle=POOL_STYLE[pooling],
                      marker="o", markersize=3, label="CLS" if pooling == "cls" else "QuadPool")
        if column == "semcor_acc":
            ax_s.axhline(0.25, color=MUTED, lw=1)
            ax_s.text(0, 0.21, "chance (0.25)", ha="left", va="bottom", fontsize=7, color=MUTED)
        ax_s.set_ylim(*ylim)
        ax_s.set_xticks([0, 1000, 2000], ["0", "1k", "2k"])
        ax_s.set_xlabel("Stage-1 update")
        ax_s.set_title(title, loc="left")
        ax_s.legend(loc="lower right", fontsize=7)
    save(fig, "fig3_learning_curves.png")


# ---------------------------------------------------------------- figure 4/5: confusion + PR
def confusion_pair():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, (title, pred, df) in zip(axes, (
        ("(a) Dev, QuadPool + SemCor (3-seed mean)", dev_selected, dev),
        ("(b) Test, locked train+dev refit", test_final, test),
    )):
        matrix = confusion_matrix(to_classes(df["average"].to_numpy()), to_classes(pred), labels=[1, 2, 3, 4, 5])
        image = ax.imshow(matrix, cmap="Blues", vmin=0)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, value, ha="center", va="center", fontsize=8,
                    color="white" if value > matrix.max() * 0.55 else INK)
        ax.set_xticks(range(5), range(1, 6))
        ax.set_yticks(range(5), range(1, 6))
        ax.set_xlabel("Predicted rating (rounded)")
        ax.set_ylabel("Gold rating (rounded)")
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(False)
        ax.spines[:].set_visible(False)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).outline.set_visible(False)
    fig.tight_layout(w_pad=2)
    save(fig, "fig4_confusion.png")


def pr_pair():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    ap = {}
    for ax, (title, key, pred, df) in zip(axes, (
        ("(a) Dev", "dev", dev_selected, dev),
        ("(b) Test", "test", test_final, test),
    )):
        gold = to_classes(df["average"].to_numpy())
        ap[key] = {}
        for label, color in zip(range(1, 6), colors):
            positive = (gold == label).astype(int)
            scores = -np.abs(pred - label)  # closeness to the class centre, as in the notebook
            precision, recall, _ = precision_recall_curve(positive, scores)
            ap[key][label] = float(average_precision_score(positive, scores))
            ax.plot(recall, precision, color=color, lw=1.5, label=f"Class {label} (AP {ap[key][label]:.2f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall")
        ax.set_title(title, loc="left")
        ax.legend(loc="upper right", fontsize=7)
    axes[0].set_ylabel("Precision")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig5_pr_curves.png")
    return ap


def test_classification():
    """Main-text figure: confusion matrix and PR curves of the locked test predictions side by side."""
    fig, (ax_cm, ax_pr) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    gold = to_classes(test["average"].to_numpy())
    matrix = confusion_matrix(gold, to_classes(test_final), labels=[1, 2, 3, 4, 5])
    ax_cm.imshow(matrix, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(matrix):
        ax_cm.text(j, i, value, ha="center", va="center", fontsize=8, color="white" if value > matrix.max() * 0.55 else INK)
    ax_cm.set_xticks(range(5), range(1, 6))
    ax_cm.set_yticks(range(5), range(1, 6))
    ax_cm.set_xlabel("Predicted rating (rounded)")
    ax_cm.set_ylabel("Gold rating (rounded)")
    ax_cm.set_title("(a) Confusion matrix", loc="left")
    ax_cm.grid(False)
    ax_cm.spines[:].set_visible(False)
    for label, color in zip(range(1, 6), [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]):
        positive = (gold == label).astype(int)
        scores = -np.abs(test_final - label)
        precision, recall, _ = precision_recall_curve(positive, scores)
        ax_pr.plot(recall, precision, color=color, lw=1.5,
                   label=f"Class {label} (AP {average_precision_score(positive, scores):.2f})")
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("(b) Precision–recall curves", loc="left")
    ax_pr.legend(loc="upper right", fontsize=7)
    fig.tight_layout(w_pad=2)
    save(fig, "fig5_test_classification.png")


# ---------------------------------------------------------------- figure 6: error analysis
def story_type_table(pred, df):
    frame = df.assign(pred=pred, error=np.abs(pred - df["average"]))
    rows = {}
    for story_type, part in frame.groupby("story_type"):
        rows[story_type] = {
            "n": len(part),
            "spearman": float(spearmanr(part["pred"], part["average"])[0]),
            "acc_sd": acc_at_sd(part["pred"].to_numpy(), part["average"].to_numpy(), part["stdev"].to_numpy()),
            "mae": float(part["error"].mean()),
        }
    return rows


def pair_swaps(pred, df):
    frame = df.assign(pred=pred).sort_values(["story_id", "judged_meaning"])
    pairs = frame.groupby("story_id").agg(
        story_type=("story_type", "first"),
        gold_gap=("average", lambda g: g.iloc[0] - g.iloc[-1]),
        pred_gap=("pred", lambda p: p.iloc[0] - p.iloc[-1]),
    )
    clear = pairs[pairs["gold_gap"].abs() > 1]
    swapped = np.sign(clear["gold_gap"]) != np.sign(clear["pred_gap"])
    return {t: {"clear_pairs": int(len(g)), "swap_rate": float(swapped[g.index].mean())} for t, g in clear.groupby("story_type")}


def error_figure(by_type):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.2]})
    x = np.arange(2)
    for offset, (split, color) in zip((-0.17, 0.17), (("dev", BLUE), ("test", ORANGE))):
        values = [by_type[split][t]["spearman"] for t in ("ended", "open-ended")]
        ax_a.bar(x + offset, values, width=0.3, color=color, label=split.capitalize(), zorder=2)
        for xi, v in zip(x + offset, values):
            ax_a.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.4, color=INK)
    ax_a.set_xticks(x, ["Stories with an ending", "Open-ended stories"])
    ax_a.set_ylim(0.5, 0.86)
    ax_a.set_ylabel("Spearman")
    ax_a.set_title("(a) Spearman by story type", loc="left")
    ax_a.grid(axis="x", visible=False)
    ax_a.legend(loc="upper right")

    bins = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    for offset, (split, pred, df, color) in zip((-0.17, 0.17), (("Dev", dev_selected, dev, BLUE), ("Test", test_final, test, ORANGE))):
        error = np.abs(pred - df["average"].to_numpy())
        bucket = pd.cut(df["average"], bins=bins, labels=[1, 2, 3, 4, 5])
        means = pd.Series(error).groupby(bucket.to_numpy(), observed=False).mean()
        ax_b.bar(np.arange(5) + offset, means.values, width=0.3, color=color, label=split, zorder=2)
    ax_b.set_xticks(range(5), ["1", "2", "3", "4", "5"])
    ax_b.set_xlabel("Gold rating (rounded)")
    ax_b.set_ylabel("Mean absolute error")
    ax_b.set_title("(b) Error by gold rating", loc="left")
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(loc="upper right")
    fig.tight_layout(w_pad=2)
    save(fig, "fig6_error_analysis.png")


# ---------------------------------------------------------------- figure 7: leaderboard
LEADERBOARD = [  # Gehring et al. (2026), Table 2: (team, Acc@SD, Spearman, average, system type)
    ("SRCB", 0.933, 0.856, 0.895, "LLM"), ("UAlberta", 0.925, 0.840, 0.882, "hybrid"),
    ("Team p1", 0.924, 0.838, 0.881, "LLM"), ("COGNAC", 0.884, 0.835, 0.859, "LLM"),
    ("Sabanci_group4", 0.900, 0.805, 0.853, "LLM"), ("CiNet_Handai_Kyodai", 0.901, 0.792, 0.847, "hybrid"),
    ("ChulaNLP", 0.829, 0.719, 0.774, "LLM"), ("JCT 2026", 0.820, 0.712, 0.766, "hybrid"),
    ("NCL-UoR", 0.794, 0.731, 0.762, "LLM"), ("SwanNLP", 0.797, 0.723, 0.760, "LLM"),
    ("CUCLASIC", 0.768, 0.727, 0.747, "LLM"), ("ConText", 0.776, 0.698, 0.736, "encoder"),
    ("Guys_LLM", 0.788, 0.679, 0.734, "encoder"), ("SU NLP 29", 0.784, 0.682, 0.733, "encoder"),
]
REFERENCE_LINES = {"Human performance": 0.864, "GPT-4o zero-shot baseline": 0.756}


def leaderboard_figure(ours):
    entries = [(team, avg, kind) for team, _, _, avg, kind in LEADERBOARD]
    entries.append(("Ours (Group 20, post-hoc)", ours, "ours"))
    entries.sort(key=lambda item: item[1], reverse=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    y = np.arange(len(entries))[::-1]
    for yi, (team, avg, kind) in zip(y, entries):
        color = ORANGE if kind == "ours" else ("#b9b8b2" if kind == "encoder" else "#d9d8d3")
        ax.barh(yi, avg, height=0.62, color=color, zorder=2)
        tag = {"LLM": "LLM", "hybrid": "LLM + encoder", "encoder": "encoder only", "ours": "encoder only"}[kind]
        ax.text(avg + 0.004, yi, f"{avg:.3f}  ·  {tag}", va="center", fontsize=7.2, zorder=4,
                color=INK if kind == "ours" else INK_2, weight="bold" if kind == "ours" else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    for label, value in REFERENCE_LINES.items():
        ax.axvline(value, color=INK_2, lw=0.9, linestyle=(0, (3, 2)), zorder=1)
        ax.text(value, len(entries) - 0.25, label, ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_yticks(y, [team for team, _, _ in entries], fontsize=7.6)
    ax.set_xlim(0.6, 0.97)
    ax.set_ylim(-0.7, len(entries) + 0.5)
    ax.set_xlabel("Official test score (mean of Spearman and Acc@SD)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig7_leaderboard.png")


# ---------------------------------------------------------------- appendix: per-arm confusion
def arm_confusions():
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    gold = to_classes(dev["average"].to_numpy())
    for ax, arm in zip(axes, ARMS):
        matrix = confusion_matrix(gold, to_classes(ARM_DEV[arm]["calibrated"]), labels=[1, 2, 3, 4, 5])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=95)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, value, ha="center", va="center", fontsize=6.5, color="white" if value > 50 else INK)
        ax.set_xticks(range(5), range(1, 6), fontsize=7)
        ax.set_yticks(range(5), range(1, 6), fontsize=7)
        ax.set_title(ARM_LABEL[arm], fontsize=7.6)
        ax.set_xlabel("Predicted", fontsize=7)
        ax.grid(False)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Gold", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    save(fig, "figA_arm_confusions.png")


if __name__ == "__main__":
    pipeline_figure()
    ablation_figure()
    curves_figure()
    confusion_pair()
    ap = pr_pair()
    test_classification()
    by_type = {"dev": story_type_table(dev_selected, dev), "test": story_type_table(test_final, test)}
    error_figure(by_type)
    test_metrics = full_metrics(test_final, test)
    leaderboard_figure(test_metrics["official_average"])
    arm_confusions()

    tables = {
        "dev_selected": full_metrics(dev_selected, dev),
        "test_final": test_metrics,
        "dev_arms_seed_mean_predictions": {arm: full_metrics(ARM_DEV[arm]["calibrated"], dev) for arm in ARMS},
        "dev_arms_raw_seed_mean_predictions": {arm: full_metrics(ARM_DEV[arm]["raw"], dev) for arm in ARMS},
        "by_story_type": by_type,
        "pair_swaps": {"dev": pair_swaps(dev_selected, dev), "test": pair_swaps(test_final, test)},
        "average_precision": ap,
        "stage1": {p: {"best_update": int(STAGE1[p].loc[STAGE1[p]["semcor_acc"].idxmax(), "update"]),
                       "best_acc": float(STAGE1[p]["semcor_acc"].max()),
                       "start_acc": float(STAGE1[p]["semcor_acc"].iloc[0])} for p in STAGE1},
    }
    with open(OUT / "tables.json", "w", encoding="utf-8") as file:
        json.dump(tables, file, indent=2)
    print(json.dumps(tables, indent=2))
