"""Deploy SmartFarm to a Hugging Face Docker Space.

Usage (after `hf auth login` with a write token):
    .venv\\Scripts\\python scripts\\deploy_hf.py [space-name]

Copies every git-tracked file into a staging folder, prepends the Space config header to
the README, and uploads it. Binary files (models, soil maps) go through HF's Xet storage.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE_HEADER = """---
title: SmartFarm AI
emoji: 🌱
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Crop advice, weather forecast, leaf disease and fruit check
---

"""


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "smartfarm-ai"
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.splitlines()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for f in files:
            dest = stage / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, dest)
        readme = stage / "README.md"
        readme.write_text(SPACE_HEADER + readme.read_text(encoding="utf-8"), encoding="utf-8")
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=stage,
                          commit_message="Deploy SmartFarm from GitHub main")
    print(f"Deployed: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
