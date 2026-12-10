# Font-corpus similarity analysis

9612 usable font units from 2016 families. Cost is the share of ink that does not overlap after a shift of up to 4 px, averaged over fonts that drew both marks. It measures resemblance under this renderer, not how often an OCR model confuses two marks.

## Coverage

Fonts are admitted if they draw all 52 plain letters, but the table has 77 symbols, so pairs that involve digits or punctuation are averaged over fewer fonts.

- fewest fonts behind any pair: 0
- pairs backed by fewer than 1000 fonts: 76 of 2926
- pairs backed by fewer than 5000 fonts: 76

Least-covered pairs: ` !` 0, ` "` 0, ` #` 0, ` '` 0, ` (` 0, ` )` 0, ` +` 0, ` ,` 0, ` -` 0, ` .` 0

## Asymmetry

Only the first glyph is shifted, so `cost(A,B)` and `cost(B,A)` can differ; the table stores their mean. Over pair means: median |A→B − B→A| = 0.0000, max = 0.0001.

## Instance vs family weighting

Instance weighting counts every font unit once, so a family with many weights counts many times. Family weighting gives each family the same total weight.

- Spearman rank correlation over 2926 pairs: 0.9980
- mean |difference|: 0.0078, max: 0.0693

- overlap of the 50 closest pairs: 48/50

| pair | instance | family |
|---|---|---|
| `I` `l` | 0.237 | 0.306 |
| `b` `p` | 0.333 | 0.387 |
| `h` `n` | 0.225 | 0.277 |
| `d` `q` | 0.324 | 0.375 |
| `O` `Q` | 0.172 | 0.220 |
| `v` `y` | 0.373 | 0.422 |
| `8` `B` | 0.391 | 0.439 |
| `!` `I` | 0.374 | 0.422 |

## Old 3-font table vs corpus

Old source: `hand:hand_seed.yaml+ink-overlap size=72 canvas=160 shift=4 fonts=Bradley Hand Bold.ttf,MarkerFelt.ttc,Noteworthy.ttc`

- Spearman rank correlation, old vs corpus (instance): 0.9400
- old vs corpus (family): 0.9447
- mean corpus cost 0.758, mean old cost 0.774

Largest moves:

| pair | old | corpus |
|---|---|---|
| `9` `g` | 0.300 | 0.721 |
| `5` `s` | 0.300 | 0.685 |
| `9` `q` | 0.350 | 0.686 |
| `0` `o` | 0.250 | 0.557 |
| `P` `R` | 0.545 | 0.282 |
| `h` `n` | 0.478 | 0.225 |
| `u` `v` | 0.350 | 0.601 |
| `0` `O` | 0.250 | 0.498 |
| `2` `z` | 0.350 | 0.571 |
| `G` `O` | 0.557 | 0.344 |

## Hand-seed overrides

The committed table is the corpus cost, lowered where the hand seed lists a cheaper pair.

- single-character pairs lowered by the hand seed: 12 of 2926
- multi-character pairs (hand list only, never measured): 8

| pair | corpus | committed |
|---|---|---|
| `9` `g` | 0.721 | 0.300 |
| `5` `s` | 0.685 | 0.300 |
| `9` `q` | 0.686 | 0.350 |
| `0` `o` | 0.557 | 0.250 |
| `u` `v` | 0.601 | 0.350 |
| `0` `O` | 0.498 | 0.250 |
| `2` `z` | 0.571 | 0.350 |
| `5` `S` | 0.440 | 0.300 |
| `2` `Z` | 0.488 | 0.350 |
| `1` `l` | 0.346 | 0.300 |
| `1` `I` | 0.316 | 0.300 |
| `a` `o` | 0.407 | 0.400 |

## Closest pairs

| pair | mean | p10 | median | fonts |
|---|---|---|---|---|
| `O` `Q` | 0.172 | 0.093 | 0.143 | 9612 |
| `h` `n` | 0.225 | 0.143 | 0.187 | 9612 |
| `I` `l` | 0.237 | 0.038 | 0.201 | 9612 |
| `E` `F` | 0.275 | 0.172 | 0.237 | 9612 |
| `P` `R` | 0.282 | 0.181 | 0.254 | 9612 |
| `b` `h` | 0.286 | 0.151 | 0.251 | 9612 |
| `i` `l` | 0.291 | 0.152 | 0.260 | 9612 |
| `C` `G` | 0.304 | 0.181 | 0.282 | 9612 |
| `c` `o` | 0.311 | 0.178 | 0.314 | 9612 |
| `1` `I` | 0.316 | 0.152 | 0.293 | 9612 |
| `d` `q` | 0.324 | 0.226 | 0.290 | 9612 |
| `c` `e` | 0.326 | 0.215 | 0.318 | 9612 |
| `b` `p` | 0.333 | 0.228 | 0.287 | 9612 |
| `G` `O` | 0.344 | 0.184 | 0.324 | 9612 |
| `I` `i` | 0.345 | 0.176 | 0.316 | 9612 |
| `1` `l` | 0.346 | 0.182 | 0.321 | 9612 |
| `e` `o` | 0.349 | 0.208 | 0.331 | 9612 |
| `B` `E` | 0.350 | 0.243 | 0.325 | 9612 |
| `I` `T` | 0.353 | 0.255 | 0.337 | 9612 |
| `C` `O` | 0.353 | 0.176 | 0.346 | 9612 |

## Typography dependence

The mean hides pairs that are near-identical in some fonts and different in most. `<0.2` is the share of fonts where the pair costs under 0.2.

| pair | mean | p5 | p25 | median | p75 | <0.2 | fonts |
|---|---|---|---|---|---|---|---|
| `O` `0` | 0.498 | 0.085 | 0.324 | 0.540 | 0.673 | 13% | 9612 |
| `o` `0` | 0.557 | 0.316 | 0.462 | 0.550 | 0.651 | 2% | 9612 |
| `I` `l` | 0.237 | 0.000 | 0.101 | 0.201 | 0.306 | 50% | 9612 |
| `l` `1` | 0.347 | 0.150 | 0.235 | 0.321 | 0.420 | 13% | 9612 |
| `I` `1` | 0.316 | 0.124 | 0.200 | 0.293 | 0.385 | 25% | 9612 |
| `i` `l` | 0.291 | 0.132 | 0.195 | 0.260 | 0.339 | 27% | 9612 |
| `i` `j` | 0.378 | 0.238 | 0.296 | 0.337 | 0.414 | 2% | 9612 |
| `c` `e` | 0.326 | 0.184 | 0.263 | 0.318 | 0.374 | 7% | 9612 |
| `n` `h` | 0.225 | 0.133 | 0.159 | 0.187 | 0.246 | 57% | 9612 |
| `u` `v` | 0.601 | 0.315 | 0.483 | 0.608 | 0.721 | 1% | 9612 |
| `a` `o` | 0.407 | 0.170 | 0.302 | 0.399 | 0.495 | 9% | 9612 |
| `S` `5` | 0.440 | 0.180 | 0.294 | 0.410 | 0.571 | 7% | 9612 |
| `Z` `2` | 0.488 | 0.242 | 0.357 | 0.470 | 0.615 | 1% | 9612 |
| `B` `8` | 0.391 | 0.141 | 0.253 | 0.369 | 0.504 | 14% | 9612 |
| `q` `g` | 0.393 | 0.183 | 0.239 | 0.336 | 0.540 | 11% | 9612 |
| `U` `V` | 0.660 | 0.338 | 0.542 | 0.698 | 0.794 | 1% | 9612 |
| `C` `G` | 0.304 | 0.147 | 0.231 | 0.282 | 0.336 | 15% | 9612 |
