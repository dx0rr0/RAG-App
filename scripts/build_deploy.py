"""Assemble the folder that hosts the public demo (a private repo that Render deploys).

    python scripts/build_deploy.py ../video-rag-demo          # build only
    python scripts/build_deploy.py ../video-rag-demo --push   # build, commit, push: Render redeploys

The folder gets the Dockerfile, the app's source, the prebuilt demo library
(demo/rag_demo.sqlite3), a README and a render.yaml for a free Docker web service. Keep that
repo private: the library holds full transcripts of other people's talks. The OpenRouter key is
never copied: set OPENROUTER_API_KEY in the host's environment settings.
"""

import shutil
import subprocess
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_DB = ROOT / "demo" / "rag_demo.sqlite3"

README = """# Video RAG: public demo

Deployment copy of https://github.com/dx0rr0/RAG-App with the demo library. Chat over talks from
the AI Engineer YouTube channel; ingestion is turned off (RAG_DEMO_MODE). See demo/README.md
in the source repo for how the library was built.
"""

RENDER_YAML = """services:
  - type: web
    name: video-rag-demo
    runtime: docker
    plan: free
    healthCheckPath: /health
    envVars:
      - key: OPENROUTER_API_KEY
        sync: false
"""


def git(out, *args):
    return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(out), *args],
                          check=True, capture_output=True, text=True).stdout


def push(out):
    """Commit the folder and push it: Render redeploys the service on every push to main."""
    if not (out / ".git").is_dir():
        sys.exit(f"{out} is not a git checkout of the deploy repo; clone it first")
    git(out, "add", "-A")
    if not git(out, "status", "--porcelain").strip():
        print("Nothing changed since the last deploy.")
        return
    source = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    git(out, "commit", "-q", "-m", f"Deploy RAG-App {source}")
    git(out, "push", "-q", "origin", "HEAD:main")
    print(f"Pushed RAG-App {source}; Render is redeploying.")


def main():
    args = [arg for arg in sys.argv[1:] if arg != "--push"]
    if len(args) != 1:
        sys.exit(__doc__)
    out = Path(args[0]).resolve()
    if not DEMO_DB.is_file():
        sys.exit(f"missing {DEMO_DB}: build the demo library first (see demo/README.md)")
    with sqlite3.connect(DEMO_DB) as db:
        leftovers = sum(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                        for table in ("conversations", "messages", "jobs"))
    if leftovers:
        sys.exit("demo/rag_demo.sqlite3 still has conversations or jobs; clear them first")

    out.mkdir(parents=True, exist_ok=True)
    for name in ("Dockerfile", ".dockerignore", "pyproject.toml"):
        shutil.copy2(ROOT / name, out / name)
    if (out / "src").exists():
        shutil.rmtree(out / "src")
    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "demo").mkdir(exist_ok=True)
    shutil.copy2(DEMO_DB, out / "demo" / "rag_demo.sqlite3")
    (out / "README.md").write_text(README, encoding="utf-8")
    (out / "render.yaml").write_text(RENDER_YAML, encoding="utf-8")
    print(f"Deploy folder ready: {out}")
    if "--push" in sys.argv[1:]:
        push(out)


if __name__ == "__main__":
    main()
