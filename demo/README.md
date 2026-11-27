# Public demo

The demo is the same app with `RAG_DEMO_MODE=1`:

- The library is read-only: adding channels, refreshing them and approving transcriptions return 403, and the background worker does not start.
- Chat always checks faithfulness and never uses Jev (it is paid per query).
- Each visitor gets 10 questions per hour, and the whole demo gets 30 questions and $0.20 a day (`RAG_DEMO_PER_IP_HOUR`, `RAG_DEMO_PER_DAY`, `RAG_DEMO_USD_PER_DAY`). The counters live in memory; the real backstop is the credit limit on the demo's OpenRouter key.

## The library

`demo/rag_demo.sqlite3` holds the three latest talks of the [AI Engineer](https://www.youtube.com/@aiDotEngineer) channel as of 2026-11-27. It is not committed: it contains full transcripts of other people's talks.

| Video | Length |
|---|---|
| Why Cloudflare Became a Neolab (Michelle Chen, Cloudflare) | 20:06 |
| Execution Is Free. How Ambitious Are You? (Jason Liu, OpenAI) | 19:26 |
| Stop Building Software Factories (Justin McCarthy, Diffusion) | 18:03 |

It was built from local audio files with `qwen/qwen3-asr-0.6b`, which returns segment timestamps, so every citation links to its minute:

```powershell
$env:RAG_TRANSCRIPTION_MODEL = "qwen/qwen3-asr-0.6b"
$env:RAG_ASR_USD_PER_SECOND = "0.00000333"
$env:RAG_TRANSCRIPTION_LANGUAGE = "en"
.venv\Scripts\python.exe scripts\ingest_local_audio.py --youtube-channel https://www.youtube.com/@aiDotEngineer cYcYfM9Mvwo=audio\cYcYfM9Mvwo.mp3 bFcob2p6u3A=audio\bFcob2p6u3A.mp3 1S4hx3wgvBE=audio\1S4hx3wgvBE.mp3
```

Transcribing and embedding the 58 minutes cost $0.012, as reported by OpenRouter. Then copy `data/rag_app.sqlite3` to `demo/rag_demo.sqlite3` and delete its rows in `conversations`, `messages` and `jobs`.

`microsoft/mai-transcribe-2` was tried first ($0.10 per hour of audio): its transcripts are as good, but it returns the whole file as one segment, so citations would have no timestamp.

## Deploying to Render

Hugging Face now needs a PRO subscription for Docker Spaces, so the demo runs as a free Docker web service on Render, built from a private repo:

```powershell
.venv\Scripts\python.exe scripts\build_deploy.py ..\video-rag-demo
```

The first time, push that folder to a private GitHub repo and create a Web Service from it on Render (it reads `render.yaml`: Docker, free plan, health check on `/health`) and set `OPENROUTER_API_KEY` in its environment. Use a key with a credit limit. Free services sleep after 15 minutes without traffic and take up to a minute to wake.

After that, one command redeploys: it rebuilds the folder, commits it with the RAG-App commit it came from, and pushes; Render redeploys on every push to `main`.

```powershell
.venv\Scripts\python.exe scripts\build_deploy.py ..\video-rag-demo --push
```

To run the demo image locally: `docker build -t video-rag-demo .` and `docker run --env-file .env -p 7860:7860 video-rag-demo`.
