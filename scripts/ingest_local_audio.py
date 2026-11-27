"""Index audio files you already have: YouTube videos, podcast episodes or any recording.

YouTube videos (titles from YouTube's public oEmbed endpoint, citations link to the minute):

    python scripts/ingest_local_audio.py --youtube-channel https://www.youtube.com/@aiDotEngineer \
        VIDEO_ID=path/to/audio.mp3 [VIDEO_ID=path ...]

Any other audio (a podcast, a meeting, a lecture), grouped under a collection name:

    python scripts/ingest_local_audio.py --collection "My podcast" \
        "Episode 12: Evals=path/to/ep12.mp3" [TITLE=path ...]

The duration comes from ffprobe. Each file is compressed to mono 16 kHz Ogg Opus before
transcription, so long recordings stay under the provider's size limit. The usual cost cap
(RAG_MAX_BATCH_USD) still applies, and the script prints the estimated and the recorded cost of
every file, and the key's real spend before and after.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from rag_app.adapters.config import get_settings
from rag_app.adapters.openrouter import OpenRouterAdapter
from rag_app.adapters.sqlite_store import SQLiteStore
from rag_app.application.ingestion import IngestionService
from rag_app.domain.validation import validate_youtube_channel_url

# Recordings that are not on YouTube get this URL scheme: nothing to link to, only a timestamp.
LOCAL_SCHEME = "audio:"


def oembed(video_id):
    url = "https://www.youtube.com/oembed?" + urllib.parse.urlencode(
        {"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"})
    with urllib.request.urlopen(url, timeout=20) as response:
        return json.load(response)


def duration_seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return int(round(float(out.strip())))


def compress(source, target_dir):
    target = Path(target_dir) / (Path(source).stem + ".ogg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "libopus", "-b:a", "24k", str(target)], check=True)
    return target


def file_id(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "audio-" + digest.hexdigest()[:12]


def key_usage(api_key):
    """What OpenRouter has charged this key so far, in USD: the real cost, not an estimate."""
    request = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                     headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(request, timeout=20) as response:
        data = json.load(response)["data"]
    return float(data.get("usage") or 0), data.get("limit")


class LocalAudio:
    """Stands in for the YouTube adapter: 'downloads' by compressing the file given for the item."""

    def __init__(self, files):
        self.files = files

    def download_audio(self, url, output_dir):
        if url.startswith(LOCAL_SCHEME):
            item_id = url[len(LOCAL_SCHEME):]
        else:
            item_id = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["v"][0]
        return compress(self.files[item_id], output_dir)


def parse_items(items):
    pairs = []
    for item in items:
        key, _, path = item.rpartition("=")
        if not key or not Path(path).is_file():
            sys.exit(f"not a KEY=existing-file pair: {item}")
        pairs.append((key, Path(path)))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--youtube-channel", "--channel-url", dest="youtube_channel",
                        help="items are VIDEO_ID=AUDIO")
    source.add_argument("--collection", help="items are TITLE=AUDIO")
    parser.add_argument("items", nargs="+", metavar="KEY=AUDIO")
    args = parser.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("ffmpeg and ffprobe must be on PATH")
    pairs = parse_items(args.items)

    settings = get_settings()
    if not settings.openrouter_api_key:
        sys.exit("OPENROUTER_API_KEY is not set")
    store = SQLiteStore(settings.database_path)
    store.initialize()

    files, videos = {}, []
    if args.youtube_channel:
        channel_url = validate_youtube_channel_url(args.youtube_channel)
        channel_title = channel_url
        for video_id, path in pairs:
            meta = oembed(video_id)
            channel_title = meta.get("author_name") or channel_title
            files[video_id] = path
            videos.append({"id": video_id, "title": meta["title"], "url": f"https://www.youtube.com/watch?v={video_id}",
                           "duration_seconds": duration_seconds(path), "published_at": None})
    else:
        channel_url, channel_title = LOCAL_SCHEME + args.collection, args.collection
        for title, path in pairs:
            item_id = file_id(path)
            files[item_id] = path
            videos.append({"id": item_id, "title": title, "url": LOCAL_SCHEME + item_id,
                           "duration_seconds": duration_seconds(path), "published_at": None})
    channel = store.get_channel_by_url(channel_url) or store.save_channel(
        {"id": channel_url, "url": channel_url, "title": channel_title})
    store.upsert_videos([dict(v, channel_id=channel["id"]) for v in videos])
    store.mark_channel_scanned(channel["id"])

    print(f"model={settings.transcription_model} language={settings.transcription_language or 'auto'} "
          f"usd/s={settings.asr_usd_per_second}")
    used_before, limit = key_usage(settings.openrouter_api_key)
    print(f"key usage before: ${used_before:.4f} (limit: {limit})")
    ingestion = IngestionService(store, LocalAudio(files), OpenRouterAdapter(settings), settings)
    batch = ingestion.approve(list(files))
    print(f"queued {batch['queued']} file(s), estimated ${batch['estimated_cost_usd']:.4f}")
    while ingestion.process_next():
        pass

    for job in store.list_jobs(limit=len(files)):
        video = store.get_video(job["video_id"])
        print(f"{video['id']} {video['status']:<12} est ${job['estimated_cost_usd']:.4f} "
              f"recorded ${float(job.get('actual_cost_usd') or 0):.4f}  {video['title']}"
              + (f"\n    error: {video.get('error_message')}" if video.get("error_message") else ""))

    used_after, _ = key_usage(settings.openrouter_api_key)
    print(f"key usage after: ${used_after:.4f}  -> this run: ${used_after - used_before:.4f} "
          "(OpenRouter can take a minute to report the last calls)")


if __name__ == "__main__":
    main()
