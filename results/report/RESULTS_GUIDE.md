# Results guide: do audio embeddings track animal taxonomy?

Generated automatically by `make_report.py`. All numbers below come from the files in this folder.

## Analysis variants

- **main**: 10 ESC-50 animal classes, all clips (the headline analysis)
- **crickets**: 11 classes: adds ESC-50 'crickets' (a second insect group)
- **screened**: 10 classes, minus clips where PANNs hears a different animal (robustness)
- **freesound**: ESC-50 + Freesound animals

## Headline: class-level distance correlation

One average embedding per animal; compare distances between animals with how many taxonomic ranks apart they are. ρ > 0 means taxonomically distant animals are also acoustically distant.

| variant | model | ρ | 95% CI | Mantel p | partial ρ (AudioSet grouping removed) | p |
|---|---|---|---|---|---|---|
| main | mfcc | 0.07 | [-0.06, 0.19] | 0.351 | 0.06 | 0.364 |
| main | vggish | 0.23 | [0.13, 0.35] | 0.113 | 0.25 | 0.097 |
| main | panns | 0.25 | [0.12, 0.35] | 0.128 | 0.20 | 0.181 |
| main | clap | 0.53 | [0.48, 0.56] | 0.028 | 0.51 | 0.039 |
| crickets | mfcc | 0.33 | [0.21, 0.42] | 0.060 | 0.33 | 0.061 |
| crickets | vggish | 0.27 | [0.16, 0.37] | 0.073 | 0.27 | 0.077 |
| crickets | panns | 0.07 | [-0.01, 0.16] | 0.348 | -0.00 | 0.481 |
| crickets | clap | 0.56 | [0.50, 0.60] | 0.005 | 0.53 | 0.009 |
| screened | mfcc | 0.09 | [-0.05, 0.21] | 0.331 | 0.08 | 0.344 |
| screened | vggish | 0.25 | [0.14, 0.36] | 0.099 | 0.26 | 0.084 |
| screened | panns | 0.25 | [0.12, 0.35] | 0.118 | 0.20 | 0.172 |
| screened | clap | 0.53 | [0.49, 0.56] | 0.027 | 0.50 | 0.039 |
| freesound | mfcc | 0.16 | [0.06, 0.25] | 0.090 | 0.16 | 0.090 |
| freesound | vggish | 0.28 | [0.18, 0.35] | 0.010 | 0.28 | 0.008 |
| freesound | panns | 0.30 | [0.24, 0.36] | 0.015 | 0.34 | 0.006 |
| freesound | clap | 0.44 | [0.36, 0.48] | <0.001 | 0.47 | <0.001 |

Figure: `fig_class_rho.png`.

**How to read it.** The Mantel p-value is the test (it accounts for distances not being independent). The bootstrap CI shows how much ρ moves if you'd drawn different clips of the same animals; it does not account for having only 10 animals, so a CI above 0 with p > 0.05 means 'consistent but underpowered'. `mfcc` is the no-deep-learning baseline: a deep model is only interesting where it beats it.

The partial ρ asks whether taxonomy still matters once you remove AudioSet's pets/livestock/wild grouping (PANNs and VGGish were trained on those labels, CLAP partly on text that uses them). If partial ρ ≈ ρ, the effect isn't just the training labels.

## Clip-level correlation (sanity check)

| model | ρ | p |
|---|---|---|
| mfcc | 0.08 | 0.003 |
| vggish | 0.22 | 0.001 |
| panns | 0.41 | 0.001 |
| clap | 0.57 | 0.001 |

Mostly measures 'clips of the same animal sound alike'. Expected to be significant for every model; not the finding.

## Each animal's nearest other animal (main variant)

`nearest_class.csv`. `matches_taxonomy` = the acoustically nearest animal is also (one of) the taxonomically nearest.

| class | mfcc | vggish | panns | clap | taxonomically closest |
|---|---|---|---|---|---|
| cat | rooster | rooster | dog ✓ | sheep | dog |
| cow | hen | insects | pig | sheep ✓ | sheep |
| crow | frog | cat | frog | rooster ✓ | hen, rooster |
| dog | hen | hen | pig | rooster | cat |
| frog | crow ✓ | cat ✓ | insects | hen ✓ | cat, cow, crow, dog, hen, pig, rooster, sheep |
| hen | dog | cat | rooster ✓ | rooster ✓ | rooster |
| insects | cat | cow | frog | sheep | (all equally distant) |
| pig | cow ✓ | hen | dog | cow ✓ | cow, sheep |
| rooster | cat | cat | hen ✓ | hen ✓ | hen |
| sheep | cow ✓ | cow ✓ | pig | cow ✓ | cow |

✓ = matches. Matches per model (out of 9 scorable animals): mfcc 3, vggish 2, panns 3, clap 7. A random nearest neighbour would match 2.0 on average (frog matches almost anything), so compare against that, not against zero.

## Leave-one-class-out

`leave_one_class_out.csv`, `fig_loo.png`. Range of ρ when any one animal is removed:

- mfcc: -0.02 to 0.17
- vggish: 0.00 to 0.35
- panns: 0.11 to 0.36
- clap: 0.14 to 0.72

If removing one animal flips the sign or makes ρ jump, say which one. That animal is driving the result.

## Hierarchical retrieval

`retrieval_all.csv`, `fig_retrieval_lift.png`. For each clip, take its 5 nearest neighbours that are NOT the same animal and NOT cut from the same recording; precision@5 = share that are in the same class/order/family/... ; chance = same with random neighbours.

| model | phylum | class | order | family | genus | species |
|---|---|---|---|---|---|---|
| mfcc | 0.84 (0.80) | 0.33 (0.29) | 0.22 (0.12) | 0.09 (0.05) | 0.02 (0.02) | 0.03 (0.03) |
| vggish | 0.84 (0.80) | 0.30 (0.29) | 0.21 (0.12) | 0.13 (0.05) | 0.06 (0.02) | 0.07 (0.03) |
| panns | 0.85 (0.80) | 0.61 (0.29) | 0.49 (0.12) | 0.30 (0.05) | 0.23 (0.02) | 0.27 (0.03) |
| clap | 0.90 (0.80) | 0.67 (0.29) | 0.53 (0.12) | 0.47 (0.05) | 0.22 (0.02) | 0.26 (0.03) |

Cell = model (chance). Species level for 'other animals' is only ever rooster↔hen.

The `all_neighbours` rows in the CSV are the version from the slides (same-animal neighbours allowed); they're much higher because the models separate the 10 animals well.

## Is CLAP's advantage coming from language? (`clap_text_test.csv`)

CLAP's text encoder embedded only the animal NAMES (no audio). Then: does the word map track taxonomy, how similar is CLAP's audio map to its word map, and does audio still track taxonomy once the word map is removed (partial Mantel)?

| variant | animals | audio vs taxonomy | words vs taxonomy | audio vs words | audio vs taxonomy, words removed |
|---|---|---|---|---|---|
| main | 10 | 0.53 (p 0.028) | 0.54 (p 0.003) | 0.56 (p 0.005) | 0.33 (p 0.111) |
| crickets | 11 | 0.56 (p 0.006) | 0.56 (p 0.001) | 0.58 (p <0.001) | 0.35 (p 0.052) |
| freesound | 21 | 0.43 (p <0.001) | 0.54 (p <0.001) | 0.48 (p <0.001) | 0.23 (p 0.012) |

Reading: the animal names alone track taxonomy about as well as CLAP's audio, and the two maps are strongly related, so much of CLAP's taxonomy signal overlaps with how language organizes animals. With 21 animals, audio still carries some taxonomy beyond the words (last column), at roughly the level PANNs and VGGish reach from sound alone. This was computed before the duplicate-recording fix (see Data notes); that fix moved every other number by less than 0.02.

## Data notes

- Freesound clips per animal (compare with `freesound_targets.csv`: a target missing here returned no usable clips): duck 40, horse 40, owl 40, seagull 40, wolf 40, goat 34, lion 32, tiger 26, elephant 23, monkey 10, toad 4. Animals with few clips have noisier averages; treat their placement with caution.
- Recordings saved under two different animal labels were removed from every variant (`dropped_clips.csv`): 8 Freesound sounds that matched both the lion and tiger searches (16 clips), and 2 ESC-50 source recordings cut into both rooster and hen clips (5 clips). Left in, they would artificially pull those pairs together.

## Suggested questions for the analysis

1. Which model tracks taxonomy best, and does it beat the MFCC baseline?
2. Does controlling for AudioSet grouping change anything? (ρ vs partial ρ)
3. Which pairs break the pattern? (nearest-class table: e.g. animals that sound alike but are distant: same call *type*, similar pitch, similar recording conditions)
4. Is the result robust? (crickets variant, screened variant, leave-one-out)
5. Back to the dragon: which real animals do the embeddings put close together across big taxonomic gaps?

## Caveats to state in the report

- Only 10 animals (45 pairs): the class-level test has low power.
- Rooster and hen are the same species (crowing vs clucking).
- 'insects', 'frog', 'crow' mix species; they're scored only down to the rank that is known.
- 400 clips come from 267 original recordings; same-recording clips are never counted as neighbours.
- Linnaean ranks are a coarse stand-in for evolutionary distance.
