"""Assemble the folder that hosts the public demo (a private repo that Render deploys).

    python scripts/build_deploy.py ../video-rag-demo

The folder gets the Dockerfile, the app's source, the prebuilt demo library
(demo/rag_demo.sqlite3), a README and a render.yaml for a free Docker web service. Keep that
repo private: the library holds full transcripts of other people's talks. The OpenRouter key is
never copied: set OPENROUTER_API_KEY in the host's environment settings.
"""

import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_DB = ROOT / "demo" / "rag_demo.sqlite3"

README = """# Video RAG: public demo

Deployment copy of https://github.com/dx0rr0/RAG-App with the demo library. Chat over three talks
from the AI Engineer YouTube channel; ingestion is turned off (RAG_DEMO_MODE). See demo/README.md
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


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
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


if __name__ == "__main__":
    main()
