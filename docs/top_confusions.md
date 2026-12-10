# Cheapest non-identical substitutions

One-character costs are the share of ink that does not overlap.
A hand-listed pair can only make that cheaper. Two-letter pairs are only the hand list.
Phase 3a (baseline confusions) was not run: the recognizer trainer already holds TrOCR.

| ref | hyp | cost |
|---|---|---|
| `O` | `Q` | 0.172 |
| `Q` | `O` | 0.172 |
| `h` | `n` | 0.225 |
| `n` | `h` | 0.225 |
| `I` | `l` | 0.237 |
| `l` | `I` | 0.237 |
| `0` | `O` | 0.250 |
| `0` | `o` | 0.250 |
| `O` | `0` | 0.250 |
| `d` | `ol` | 0.250 |
| `m` | `rn` | 0.250 |
| `o` | `0` | 0.250 |
| `ol` | `d` | 0.250 |
| `rn` | `m` | 0.250 |
| `E` | `F` | 0.275 |
| `F` | `E` | 0.275 |
| `P` | `R` | 0.282 |
| `R` | `P` | 0.282 |
| `b` | `h` | 0.286 |
| `h` | `b` | 0.286 |
| `i` | `l` | 0.291 |
| `l` | `i` | 0.291 |
| `1` | `I` | 0.300 |
| `1` | `l` | 0.300 |
| `5` | `S` | 0.300 |
| `5` | `s` | 0.300 |
| `9` | `g` | 0.300 |
| `I` | `1` | 0.300 |
| `S` | `5` | 0.300 |
| `cl` | `d` | 0.300 |
| `d` | `cl` | 0.300 |
| `g` | `9` | 0.300 |
| `l` | `1` | 0.300 |
| `s` | `5` | 0.300 |
| `vv` | `w` | 0.300 |
| `w` | `vv` | 0.300 |
| `C` | `G` | 0.304 |
| `G` | `C` | 0.304 |
| `c` | `o` | 0.311 |
| `o` | `c` | 0.311 |
| `d` | `q` | 0.324 |
| `q` | `d` | 0.324 |
| `c` | `e` | 0.326 |
| `e` | `c` | 0.326 |
| `b` | `p` | 0.333 |
| `p` | `b` | 0.333 |
| `G` | `O` | 0.344 |
| `O` | `G` | 0.344 |
| `I` | `i` | 0.345 |
| `i` | `I` | 0.345 |
