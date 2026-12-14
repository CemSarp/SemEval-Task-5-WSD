"""Run the local demo:  python -m app  [--port 8000] [--weights PATH] [--device auto|cpu|mps|cuda] [--no-model]"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import uvicorn

from app.server import ROOT, create_app


def main():
    parser = argparse.ArgumentParser(description="AmbiStory plausibility demo (Group 20, SemEval-2026 Task 5)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--weights", default=str(ROOT / "artifacts" / "stage2_final_refit.pt"),
                        help="checkpoint written by the notebook's final refit")
    parser.add_argument("--device", default="auto", help="auto picks cuda, then mps, then cpu")
    parser.add_argument("--no-model", action="store_true", help="browse data and results without loading the model")
    parser.add_argument("--behind-proxy", action="store_true",
                        help="rate-limit by the last X-Forwarded-For hop (set when a reverse proxy such as Hugging Face Spaces is in front)")
    parser.add_argument("--wait-for-model", action="store_true",
                        help="load the model before accepting requests (for hosts such as Cloud Run that throttle idle CPU)")
    args = parser.parse_args()

    app = create_app(Path(args.weights), device=args.device, load_model=not args.no_model, behind_proxy=args.behind_proxy, wait_for_model=args.wait_for_model)
    print(f"Open http://{args.host}:{args.port}  (the model loads in the background; status is shown in the page)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
