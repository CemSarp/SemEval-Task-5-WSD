"""Check that the app rebuilds the trained model correctly.

Scores the test rows with artifacts/stage2_final_refit.pt, applies the same setup-mean calibration,
and compares the result with the predictions the notebook saved during the one-shot test run.
Only prediction agreement is reported; no test metrics are computed.

    python scripts/check_weights.py [--limit 120] [--device auto]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.model import PlausibilityModel, build_inputs, calibrate_setup_means  # noqa: E402
from app.server import load_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "artifacts" / "stage2_final_refit.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=0, help="score only the first N setups (0 = all 155)")
    args = parser.parse_args()

    test = load_split("test")
    if args.limit:
        test = test[test["setup_id"] < args.limit]
    model = PlausibilityModel(args.weights, args.device, progress=lambda m: print("·", m))
    built = [build_inputs(r.precontext, r.sentence, r.ending, r.homonym, r.judged_meaning, r.example_sentence) for r in test.itertuples()]
    started = time.perf_counter()
    raw = model.score([n for n, _, _ in built], [s for _, s, _ in built])
    seconds = time.perf_counter() - started
    # The notebook calibrated with the mean over all 930 rows; on a subset only the within-setup shape is comparable.
    live = calibrate_setup_means(raw, test["setup_id"].to_numpy())
    saved = test["saved"].to_numpy(float)
    if args.limit:
        live, saved = live - live.mean(), saved - saved.mean()
    diff = np.abs(live - saved)
    print(json.dumps({
        "rows": len(test), "device": model.meta["device"], "seconds": round(seconds, 1),
        "max_abs_diff": round(float(diff.max()), 4), "mean_abs_diff": round(float(diff.mean()), 4),
        "pearson_with_saved": round(float(np.corrcoef(live, saved)[0, 1]), 5),
    }, indent=2))
    if diff.max() > 0.1:
        sys.exit("Live predictions disagree with the saved ones; the model was not rebuilt correctly.")
    print("OK: the rebuilt model reproduces the saved test predictions.")


if __name__ == "__main__":
    main()
