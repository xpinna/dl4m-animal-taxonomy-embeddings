#!/usr/bin/env python3
"""
Automatic first-pass review of every clip, using PANNs as a sound tagger.

PANNs predicts 527 AudioSet tags per clip. For each clip we check:
  - other_animal : is ANOTHER category's animal audible? (e.g. "Bird" in an insects clip,
                   "Dog" in a sheep clip). This matters most for this project, because a
                   contaminating animal blurs the taxonomic signal directly.
  - speech/music : people talking or music in the background.
  - weak_own     : PANNs barely hears the labelled animal at all (possible mislabel, or
                   very quiet / distant).

Output (results/screening/):
  clip_screening.csv  one row per clip with scores, flags, top-5 tags, suggested_status
  exclude.csv         clips with an other_animal flag -> pass to run_pipeline --exclude-csv
                      for the robustness run.

This is a SUGGESTION for the human review, not a replacement: listen to flagged clips
before marking them "exclude" in the team sheet. Thresholds are deliberately simple.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_audio, load_metadata

CHICKEN = ["Chicken, rooster", "Cluck", "Crowing, cock-a-doodle-doo", "Fowl"]
BIRD = ["Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet", "Squawk"]
# AudioSet labels that count as "this animal" for each category
OWN = {
    "dog": ["Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)",
            "Canidae, dogs, wolves"],
    "cat": ["Cat", "Purr", "Meow", "Caterwaul"],
    "pig": ["Pig", "Oink"],
    "cow": ["Cattle, bovinae", "Moo"],
    "sheep": ["Sheep", "Bleat", "Goat"],
    "rooster": CHICKEN + BIRD,
    "hen": CHICKEN + BIRD,
    "crow": ["Crow", "Caw"] + BIRD,
    "frog": ["Frog", "Croak"],
    "insects": ["Insect", "Mosquito", "Fly, housefly", "Buzz", "Bee, wasp, etc.", "Cricket"],
    "crickets": ["Cricket", "Insect"],
}
OTHER_ANIMAL_LABELS = sorted({l for v in OWN.values() for l in v} |
                             {"Horse", "Neigh, whinny", "Duck", "Quack", "Goose", "Turkey",
                              "Owl", "Pigeon, dove", "Roaring cats (lions, tigers)"})
SPEECH = ["Speech", "Child speech, kid speaking", "Conversation", "Laughter"]
MUSIC = ["Music"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc50", required=True)
    ap.add_argument("--with-crickets", action="store_true")
    ap.add_argument("--out", default="results/screening")
    ap.add_argument("--other-thr", type=float, default=0.2)
    ap.add_argument("--speech-thr", type=float, default=0.3)
    ap.add_argument("--weak-thr", type=float, default=0.05)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from panns_inference import AudioTagging, labels
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    idx = {l: i for i, l in enumerate(labels)}
    missing = [l for l in set(OTHER_ANIMAL_LABELS + SPEECH + MUSIC) if l not in idx]
    if missing:
        print("WARNING: labels not found in AudioSet list (ignored):", missing)
    ids = lambda names: [idx[n] for n in names if n in idx]

    model = AudioTagging(checkpoint_path=None, device=device)
    meta = load_metadata(args.esc50, with_crickets=args.with_crickets)
    rows = []
    for i, r in meta.iterrows():
        probs, _ = model.inference(load_audio(r["path"], 32000)[None, :])
        p = probs[0]
        own = set(OWN[r["category"]])
        own_score = p[ids(list(own))].max()
        others = [l for l in OTHER_ANIMAL_LABELS if l not in own and l in idx]
        o = np.array([p[idx[l]] for l in others])
        top_other = others[int(o.argmax())]
        top5 = np.argsort(-p)[:5]
        rows.append({
            "filename": Path(r["path"]).name, "category": r["category"],
            "own_score": round(float(own_score), 3),
            "other_animal": top_other, "other_animal_score": round(float(o.max()), 3),
            "speech_score": round(float(p[ids(SPEECH)].max()), 3),
            "music_score": round(float(p[ids(MUSIC)].max()), 3),
            "top5_tags": "; ".join(f"{labels[j]} {p[j]:.2f}" for j in top5),
        })
        if (i + 1) % 50 == 0:
            print(f"  screened {i + 1}/{len(meta)}")

    df = pd.DataFrame(rows)
    df["flag_other_animal"] = df["other_animal_score"] >= args.other_thr
    df["flag_speech_music"] = (df["speech_score"] >= args.speech_thr) | (df["music_score"] >= args.speech_thr)
    df["flag_weak_own"] = df["own_score"] < args.weak_thr
    df["suggested_status"] = np.where(df["flag_other_animal"], "listen: other animal",
                             np.where(df["flag_speech_music"], "listen: speech/music",
                             np.where(df["flag_weak_own"], "listen: target faint", "ok")))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "clip_screening.csv", index=False)
    df[df["flag_other_animal"]][["filename", "category", "other_animal", "other_animal_score"]] \
        .to_csv(out / "exclude.csv", index=False)
    print(df["suggested_status"].value_counts().to_string())
    print(pd.crosstab(df["category"], df["suggested_status"]).to_string())


if __name__ == "__main__":
    main()
