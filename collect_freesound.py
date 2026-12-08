#!/usr/bin/env python3
"""
Collect extra animal clips from Freesound, formatted like ESC-50 (5 s, 44.1 kHz, mono WAV).

WHY: ESC-50 gives only 10 animal classes, mostly mammals and farm animals. To test
taxonomy properly you want more branches of the tree (e.g. more birds, a second
amphibian, big cats vs house cat, canids vs dog). This script fetches those.

SETUP (one time)
  1. Make a free account at freesound.org, then create an API key at
     https://freesound.org/apiv2/apply  (the "Client secret/Api key" field).
  2. export FREESOUND_API_KEY=your_key_here

USAGE
  python collect_freesound.py --targets freesound_targets.csv --per-class 40 --out data/freesound
  -> writes WAVs + data/freesound/clips.csv (path,category,freesound_id,license,username,source)
  -> then add each new category's taxonomy row to taxonomy.csv and run:
     python run_pipeline.py --esc50 ESC-50 --extra-csv data/freesound/clips.csv

NOTES
  * Uses the HQ MP3 previews (no OAuth needed). Fine for embeddings; cite this in your
    report. Full-quality originals need OAuth2.
  * Keeps only CC0 / CC-BY licensed sounds so you can redistribute; clips.csv keeps the
    attribution info you need for CC-BY.
  * LISTEN to a sample of what you download. Freesound tags are noisy ("lion roar"
    can be a person imitating a lion, or a movie SFX). Drop bad clips from clips.csv.
"""
import argparse
import csv
import io
import os
import time
from pathlib import Path

import librosa
import numpy as np
import requests
import soundfile as sf

API = "https://freesound.org/apiv2"
SR, DUR = 44100, 5.0
LICENSES = ('license:"Creative Commons 0" OR license:"Attribution"')


def search(query, key, page_size=150, max_dur=30):
    params = {
        "query": query,
        "filter": f"duration:[1 TO {max_dur}] ({LICENSES})",
        "fields": "id,name,tags,license,username,duration,previews",
        "page_size": page_size,
        "sort": "rating_desc",
        "token": key,
    }
    r = requests.get(f"{API}/search/text/", params=params, timeout=30)
    r.raise_for_status()
    return r.json()["results"]


def to_clip(audio_bytes):
    """Decode -> mono 44.1 kHz -> loudest 5 s window (pad if shorter)."""
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True)
    n = int(SR * DUR)
    if len(y) < n:
        return np.pad(y, (0, n - len(y)))
    # choose the 5 s window with most energy, so we keep the animal, not silence
    hop = SR // 4
    energy = [np.sum(y[s:s + n] ** 2) for s in range(0, len(y) - n + 1, hop)]
    s = int(np.argmax(energy)) * hop
    return y[s:s + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="freesound_targets.csv")
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--out", default="data/freesound")
    args = ap.parse_args()

    key = os.environ.get("FREESOUND_API_KEY")
    if not key:
        raise SystemExit("Set FREESOUND_API_KEY first (see the docstring at the top).")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    with open(args.targets) as f:
        targets = list(csv.DictReader(f))

    rows, seen_users = [], {}
    for t in targets:
        cat, query = t["category"], t["query"]
        (out / cat).mkdir(exist_ok=True)
        results = search(query, key)
        got = 0
        for snd in results:
            if got >= args.per_class:
                break
            # limit clips per uploader so one person's recording session doesn't dominate
            k = (cat, snd["username"])
            if seen_users.get(k, 0) >= 5:
                continue
            # the same sound can match two queries (e.g. "lion roar" and "tiger growl"):
            # never give one recording two different animal labels
            if any(r["freesound_id"] == snd["id"] for r in rows):
                continue
            path = out / cat / f"{snd['id']}.wav"
            try:
                if not path.exists():
                    audio = requests.get(snd["previews"]["preview-hq-mp3"], timeout=60).content
                    sf.write(path, to_clip(audio), SR, subtype="PCM_16")
                    time.sleep(0.3)  # be polite: API limit is 60 req/min
            except Exception as e:
                print(f"  skip {snd['id']}: {e}")
                continue
            seen_users[k] = seen_users.get(k, 0) + 1
            rows.append({"path": str(path), "category": cat, "freesound_id": snd["id"],
                         "license": snd["license"], "username": snd["username"],
                         "name": snd["name"], "source": "freesound"})
            got += 1
        print(f"{cat:>14}: {got} clips  (query: {query})")

    with open(out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {len(rows)} clips -> {out/'clips.csv'}")


if __name__ == "__main__":
    main()
