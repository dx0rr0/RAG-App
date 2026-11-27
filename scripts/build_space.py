"""Assemble the folder for the Hugging Face Space that hosts the public demo.

    python scripts/build_space.py ../video-rag-space

The folder gets the Dockerfile, the app's source, the prebuilt demo library
(demo/rag_demo.sqlite3) and a README whose front matter tells Hugging Face to build a
Docker Space on port 7860. Upload it with `hf upload <user>/<space> <folder> --repo-type space`.
The OpenRouter key is never copied: set it as the Space secret OPENROUTER_API_KEY.
"""

import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_DB = ROOT / "demo" / "rag_demo.sqlite3"

SPACE_README = """---
title: Video RAG
emoji: ▶️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Ask AI Engineer talks; answers cite the exact minute.
---

# Video RAG: public demo

Chat over three talks from the AI Engineer YouTube channel. Retrieval is hybrid (BM25 and
BGE-M3 embeddings fused with RRF); every claim cites a source, citations are validated and a
second model call checks that the answer is supported. Ingestion is turned off in this demo.

Source code: https://github.com/dx0rr0/RAG-App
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
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    print(f"Space folder ready: {out}")


if __name__ == "__main__":
    main()
