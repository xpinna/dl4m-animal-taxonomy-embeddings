# Do audio embeddings match taxonomic identification in animals?

Final project for **Deep Learning for Media** (NYU, Fall 2026). Xavier, Ella and Ashrita.

**Demo website:** [xpinna.github.io/dl4m-animal-taxonomy-embeddings](https://xpinna.github.io/dl4m-animal-taxonomy-embeddings/): results, and a page where you can listen to each animal’s nearest neighbours under every model.

## The question

Fantasy dragon roars are made from real animal sounds, and they sound more like a lion than like a real reptile such as the Komodo dragon. So: do animals that are close in the tree of life also *sound* alike, and do pretrained audio embedding models place them close together?

- **Modality:** audio. **Task:** similarity / retrieval.
- **Ground truth:** biological taxonomy (phylum → species) for every animal, in [`taxonomy.csv`](taxonomy.csv).

### Goals

1. Measure whether pretrained audio embeddings place animal sounds near their taxonomic relatives, both locally (a clip’s nearest neighbours) and globally (the layout of the whole space).
2. Compare models trained in different ways: sound labels (PANNs, VGGish), audio–text pairs (CLAP), and a non-deep baseline (MFCC).
3. Check that any effect is not an artifact of the training labels, of contaminated or duplicated recordings, or of a single animal.
4. Find where sound and lineage disagree, which bears on why a fantasy dragon can sound like a lion.

## Short answer

Partly. With 21 animals, every deep model’s embedding space tracks taxonomy significantly better than chance, and a non-deep baseline (MFCC) does not. CLAP, the model trained with language, tracks it best. But CLAP’s text encoder, given only the animal *names*, tracks taxonomy just as well. Much of CLAP’s advantage therefore seems to come from language knowledge about animals. The rest is roughly the acoustic signal the other models find.

| Model | Trained on | 10 animals: ρ (p) | 21 animals: ρ (p) |
|---|---|---|---|
| MFCC (baseline) | nothing: sound statistics | 0.07 (0.351) | 0.16 (0.090) |
| VGGish | AudioSet sound labels | 0.23 (0.112) | 0.28 (0.010) |
| PANNs CNN14 | AudioSet sound labels | 0.25 (0.128) | 0.30 (0.015) |
| CLAP | audio–text captions | **0.53 (0.028)** | **0.44 (<0.001)** |

ρ = Spearman correlation between embedding distance and taxonomic distance across animal pairs; p from a Mantel permutation test. Full tables, confidence intervals and figures: [`results/report/RESULTS_GUIDE.md`](results/report/RESULTS_GUIDE.md).

### Key findings

1. **Deep embeddings track taxonomy; simple sound statistics don’t.** With 21 animals, CLAP, PANNs and VGGish are all significant (Mantel p ≤ 0.015); the MFCC baseline is not (p = 0.090).
2. **CLAP tracks it best, and gets close relatives right.** Its closest animal is also a closest relative for 7 of 9 animals (chance ≈ 2), and 47% of a clip’s nearest other-animal neighbours share its family, against 5% by chance. With 21 animals, 32% share its genus (wolf–dog, lion–tiger), against 2%.
3. **Much of CLAP’s advantage comes from language.** CLAP’s text encoder, given only the animal names, tracks taxonomy as well as its audio does (ρ = 0.54). After removing that overlap, CLAP’s audio still carries some taxonomy (ρ = 0.23, p = 0.012, 21 animals), about the level of the sound-only models.
4. **The biggest split does most of the work.** Insects sound unlike every vertebrate; without them CLAP’s ρ drops from 0.53 to 0.14.
5. **Sound follows call type at least as much as lineage.** Dog and cat never end up next to each other in CLAP (bark vs meow), and insects sit nearest sheep: a drone is a drone.
6. **The results are robust** to removing background-contaminated clips, adding a second insect group, removing double-labelled recordings and controlling for AudioSet’s pets/livestock/wild labels.
7. **Ten animals are not enough.** On ESC-50 alone only CLAP is significant; the tests needed 21 animals to have enough statistical power.

## Data

- **[ESC-50](https://github.com/karolpiczak/ESC-50)**: the 10 animal classes (dog, rooster, pig, cow, frog, cat, hen, insects, sheep, crow), 40 five-second clips each, 44.1 kHz mono. The `crickets` class from "Natural soundscapes" is used as an optional 11th animal.
- **[Freesound](https://freesound.org)**: 11 more animals (lion, tiger, wolf, horse, goat, duck, owl, seagull, toad, elephant, monkey), fetched by [`collect_freesound.py`](collect_freesound.py) and cut to the same format. Only CC0 and CC BY sounds, with attribution kept in `data/freesound/clips.csv`. Alligator was a target but returned no usable clips. Toad (4 clips) and monkey (10) are thin.
- **Taxonomy:** [`taxonomy.csv`](taxonomy.csv) gives phylum, class, order, family, genus and species per animal. A rank is marked `MIXED` when an ESC-50 class covers several taxa (e.g. "frog" mixes families, and "insects" mixes orders). A `MIXED` rank never counts as shared.

### Data decisions

| Decision | Why |
|---|---|
| Clips cut from the same original recording are never each other’s neighbours | ESC-50’s 400 animal clips come from only 267 recordings; same-recording matches inflated retrieval scores (species precision@5 for VGGish dropped from 0.60 to 0.53 when we removed them) |
| Recordings saved under two different animal labels are dropped | 8 Freesound sounds matched both "lion" and "tiger"; 2 ESC-50 recordings were cut into both rooster and hen clips. They would artificially pull those animals together |
| PANNs pre-screens every clip ([`screen_clips.py`](screen_clips.py)) | Another animal in the background (birds in insect clips, a dog in a sheep clip) blurs taxonomy directly. A "screened" variant reruns everything without the 14 flagged clips |
| Freesound capped at 5 clips per uploader and each sound’s loudest 5 s window | Keeps one person’s recording session from dominating a class, and keeps the animal rather than silence |

## Models

All four are used **frozen**: we never train. The question is whether *pretrained* embeddings already reflect taxonomy, and training on our labels would teach them the answer.

| Model | Code | Sample rate | Vector | Pooling |
|---|---|---|---|---|
| MFCC baseline | librosa, 20 MFCCs, mean + std | 22.05 kHz | 40 | over time |
| VGGish | `torchvggish`, raw embeddings (no PCA/quantisation) | 16 kHz | 128 | mean over 0.96 s frames |
| PANNs CNN14 | `panns_inference` | 32 kHz | 2048 | built in |
| CLAP | `laion/clap-htsat-unfused` via `transformers` | 48 kHz | 512 | built in |

VGGish was added after the progress presentation as a second model trained on AudioSet sound labels, to check that results seen with PANNs are not specific to one model.

## How we quantify "the embedding space captures taxonomy"

**Taxonomic distance** between two animals is 6 minus the number of ranks they share from the top: rooster–hen 0 (same species), cow–sheep 2 (same family), dog–cat 3 (same order), dog–frog 5 (same phylum), dog–insects 6.

**Embedding distance** is the cosine distance between vectors.

We measure at two levels:

1. **Local: are a clip’s neighbours its relatives?** For each clip, take its *k* nearest clips that are a different animal and not from the same recording. Report the share that share its class, order, family, genus and species (**precision@k by rank**) against the share expected from random neighbours. Example: with CLAP and 10 animals, 47% of neighbours share the clip’s family against 5% by chance.
2. **Global: does the whole space follow the tree?** Average each animal’s clips into one point. Correlate all animal-to-animal embedding distances with taxonomic distances (**Spearman’s ρ**), and test it with a **Mantel permutation test**.

### Metrics not covered in class, and why they fit

- **Spearman’s ρ** measures whether two quantities rise together in *rank order* (−1 to 1) without assuming a straight-line relation. Taxonomic distance is an ordinal count of ranks, not an evenly spaced scale, so rank order is the fair comparison.
- **Mantel test.** Distances between pairs are not independent (each animal appears in many pairs), so the usual p-value for a correlation is too optimistic. The Mantel test shuffles animal identities 9,999 times and reports how often chance does as well. We checked that it gives about 5% false positives on random matrices.
- **Partial Mantel test.** The same correlation after removing a competing explanation: AudioSet’s pets / livestock / wild grouping (PANNs and VGGish were trained on those labels), or, for CLAP, the distances between the animal names in CLAP’s text space.
- **Precision@k by rank:** the share of the *k* nearest neighbours in the same taxon, always next to its chance level. (The progress presentation called this "Recall@k"; by that definition it is precision.)
- **Bootstrap 95% interval:** resample clips within each animal 1,000 times; shows how much ρ depends on which recordings we happened to get.
- **Leave-one-animal-out:** ρ recomputed without each animal in turn, to find animals that drive the result (insects do).

## Repository layout

| Path | What it is |
|---|---|
| [`notebooks/DL4M_run_all.ipynb`](notebooks/DL4M_run_all.ipynb) | One-click Colab run of everything below |
| [`src/data.py`](src/data.py) | Loads ESC-50 (+ extra clips), joins taxonomy, drops double-labelled recordings, loads and resamples audio |
| [`src/embed.py`](src/embed.py) | The four embedding backends |
| [`src/evaluate.py`](src/evaluate.py) | Distance matrices, Mantel and partial Mantel tests, precision@k by rank |
| [`src/plots.py`](src/plots.py) | Per-model figures |
| [`run_pipeline.py`](run_pipeline.py) | Embeds clips (cached per clip) and evaluates one analysis variant |
| [`screen_clips.py`](screen_clips.py) | PANNs tagging to flag clips with other animals, speech or music |
| [`collect_freesound.py`](collect_freesound.py) | Downloads extra animals from Freesound ([`freesound_targets.csv`](freesound_targets.csv)) |
| [`clap_text_test.py`](clap_text_test.py) | Does CLAP’s *text* encoder, given only animal names, also track taxonomy? |
| [`make_report.py`](make_report.py) | Combines all variants into `results/report/`, with bootstrap CIs, leave-one-out and figures |
| [`reevaluate.py`](reevaluate.py) | Re-runs evaluation from saved embeddings, optionally dropping clips, without re-embedding |
| [`results/`](results) | Every result table and figure (embeddings are not committed) |
| [`docs/`](docs) | The demo website (GitHub Pages) |

## Reproduce

**Colab (easiest).** [Open the notebook in Colab](https://colab.research.google.com/github/xpinna/dl4m-animal-taxonomy-embeddings/blob/main/notebooks/DL4M_run_all.ipynb), choose `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`. It takes about 20 minutes (up to an hour with the optional Freesound step) and downloads `taxonomy_results.zip`.

**Locally:**

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git
python screen_clips.py  --esc50 ESC-50
python run_pipeline.py  --esc50 ESC-50 --out results/main
python run_pipeline.py  --esc50 ESC-50 --out results/crickets --with-crickets
python run_pipeline.py  --esc50 ESC-50 --out results/screened --exclude-csv results/screening/exclude.csv
# optional, needs a free key from https://freesound.org/apiv2/apply/
export FREESOUND_API_KEY=...
python collect_freesound.py --per-class 40
python run_pipeline.py  --esc50 ESC-50 --out results/freesound --extra-csv data/freesound/clips.csv
python clap_text_test.py
python make_report.py
```

The first PANNs run downloads about 300 MB of weights from Zenodo, and the first CLAP run about 600 MB from Hugging Face.

## Limitations

- **Few animals.** ESC-50 has 10, so tests on those 10 have little power. Results became clear only with the 21-animal set.
- **Different sources.** The added animals come from Freesound and the original 10 from ESC-50, so recording style differs between the groups. MFCC staying non-significant suggests this does not drive the result, but we did not test it directly.
- **Call type vs lineage.** Dog and cat never end up next to each other in CLAP: a bark and a meow are different kinds of call.
- **Insects drive much of the global correlation.** Without insects, CLAP’s ρ falls from 0.53 to 0.14 (leave-one-out).
- **Coarse ground truth.** Rooster and hen are the same species, and several ESC-50 classes mix species. Linnaean ranks are a rough stand-in for evolutionary distance; divergence times (e.g. from TimeTree) would be a better target.
- **Multiple comparisons.** Four models × four variants. CLAP’s results hold under a Bonferroni correction across models with 21 animals; some 10-animal p-values do not.

## Team

| | |
|---|---|
| Ella | Data collection and taxonomy labels |
| Xavier | Pipeline, models, running experiments and gathering results |
| Ashrita | Analysis and conclusions |

## Credits and licences

ESC-50: K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015, CC BY-NC 3.0. The audio examples on the demo website are ESC-50 clips under that licence. Freesound clips are CC0 or CC BY, with per-clip attribution in `data/freesound/clips.csv` when collected. Models: [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) (Kong et al., 2020), [LAION-CLAP](https://github.com/LAION-AI/CLAP) (Wu et al., 2023), [VGGish](https://github.com/tensorflow/models/tree/master/research/audioset/vggish) (Hershey et al., 2017) via [torchvggish](https://github.com/harritaylor/torchvggish).
