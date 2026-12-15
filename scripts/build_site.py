"""Build the static demo site (GitHub Pages) into _site/:  python scripts/build_site.py

The page is the same as the local app. Without a Python server it switches to app/static/local.js: AmbiStory is read
from the task's GitHub repository, the saved predictions and results from data/, and the model runs in the browser.
Needs only pandas (no torch).
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.results import results_payload  # noqa: E402

OUT = ROOT / "_site"


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "app" / "static", OUT / "static")
    shutil.move(OUT / "static" / "index.html", OUT / "index.html")
    data = OUT / "data"
    data.mkdir()
    shutil.copy(ROOT / "artifacts_ablation" / "dev_predictions.jsonl", data / "dev_predictions.jsonl")
    shutil.copy(ROOT / "artifacts" / "final_test_predictions.jsonl", data / "test_predictions.jsonl")
    (data / "results.json").write_text(json.dumps(results_payload(), allow_nan=False))
    (OUT / ".nojekyll").write_text("")
    print(f"built {OUT} ({sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
