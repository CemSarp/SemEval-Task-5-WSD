"""Deploy the demo app to a Hugging Face Space:  python scripts/deploy_space.py <user>/<space-name>

Uploads deploy/huggingface/{Dockerfile,README.md}, with the Dockerfile pinned to the current commit
(which must already be pushed to GitHub). The Space then builds the image itself.
Needs `pip install huggingface_hub` and `hf auth login` (a token with write access).
"""

import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deploy" / "huggingface"


def main(space_id):
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    remote = subprocess.run(["git", "branch", "-r", "--contains", sha], cwd=ROOT, capture_output=True, text=True).stdout
    if not remote.strip():
        sys.exit(f"Commit {sha[:7]} is not on GitHub yet: push first, the Space clones it from there.")

    dockerfile = (SRC / "Dockerfile").read_text()
    assert "ARG REF=main" in dockerfile
    api = HfApi()
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_file(path_or_fileobj=dockerfile.replace("ARG REF=main", f"ARG REF={sha}").encode(),
                    path_in_repo="Dockerfile", repo_id=space_id, repo_type="space", commit_message=f"Deploy {sha[:7]}")
    api.upload_file(path_or_fileobj=str(SRC / "README.md"), path_in_repo="README.md", repo_id=space_id, repo_type="space",
                    commit_message=f"Deploy {sha[:7]}")
    print(f"Deployed {sha[:7]} → https://huggingface.co/spaces/{space_id} (build takes ~5-10 min)")


if __name__ == "__main__":
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit(__doc__)
    main(sys.argv[1])
