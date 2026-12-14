"""Deploy the demo app to Google Cloud Run:  python scripts/deploy_cloudrun.py [--region europe-west1]

Builds deploy/Dockerfile with Cloud Build, pinned to the current commit (which must already be on GitHub, because
the image clones the repository), and deploys it as a public, scale-to-zero service capped at one instance.
Needs the gcloud CLI, `gcloud auth login` and a default project with billing enabled.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICE = "sense-plausibility-lab"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="europe-west1")
    args = parser.parse_args()

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    on_remote = subprocess.run(["git", "branch", "-r", "--contains", sha], cwd=ROOT, capture_output=True, text=True).stdout
    if not on_remote.strip():
        sys.exit(f"Commit {sha[:7]} is not on GitHub yet: push first, the image clones it from there.")

    dockerfile = (ROOT / "deploy" / "Dockerfile").read_text()
    assert "ARG REF=main" in dockerfile
    with tempfile.TemporaryDirectory() as build_dir:
        (Path(build_dir) / "Dockerfile").write_text(dockerfile.replace("ARG REF=main", f"ARG REF={sha}"))
        subprocess.run([
            "gcloud", "run", "deploy", SERVICE, "--source", build_dir, "--region", args.region, "--quiet",
            "--allow-unauthenticated",
            "--cpu", "2", "--memory", "4Gi", "--cpu-boost",
            "--min-instances", "0", "--max-instances", "1",  # scale to zero; the cap bounds the bill under a flood
            "--concurrency", "16", "--timeout", "120",
            "--labels", f"commit={sha[:7]}",
        ], check=True)


if __name__ == "__main__":
    main()
