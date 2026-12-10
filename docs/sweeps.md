# vCER sensitivity

Rewards use the merged table. `K=1` cannot substitute a digraph in one edit,
so `d -> ol` stops being cheaper than `d -> e` until `K >= 2`.

## K and alpha

| ref | hyp | K=1 a=0.6 | K=1 a=0.8 | K=1 a=1.0 | K=2 a=0.6 | K=2 a=0.8 | K=2 a=1.0 | K=3 a=0.6 | K=3 a=0.8 | K=3 a=1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| `d` | `ol` | 0.018 | 0.024 | 0.030 | 0.450 | 0.600 | 0.750 | 0.450 | 0.600 | 0.750 |
| `d` | `e` | 0.304 | 0.406 | 0.507 | 0.304 | 0.406 | 0.507 | 0.304 | 0.406 | 0.507 |
| `world` | `vvorld` | 0.433 | 0.577 | 0.721 | 0.564 | 0.752 | 0.940 | 0.564 | 0.752 | 0.940 |
| `world` | `xorld` | 0.514 | 0.686 | 0.857 | 0.514 | 0.686 | 0.857 | 0.514 | 0.686 | 0.857 |
| `hello` | `he11o` | 0.528 | 0.704 | 0.880 | 0.528 | 0.704 | 0.880 | 0.528 | 0.704 | 0.880 |
| `hello` | `hexlo` | 0.505 | 0.674 | 0.842 | 0.505 | 0.674 | 0.842 | 0.505 | 0.674 | 0.842 |
| `the old man` | `the old man` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `the old man` | `the old man.` | 0.567 | 0.756 | 0.945 | 0.567 | 0.756 | 0.945 | 0.567 | 0.756 | 0.945 |
| `the old man` | `the old mar` | 0.566 | 0.755 | 0.944 | 0.566 | 0.755 | 0.944 | 0.566 | 0.755 | 0.944 |
| `the old man` | `iiiiiiiiiii` | 0.134 | 0.179 | 0.223 | 0.301 | 0.401 | 0.502 | 0.382 | 0.509 | 0.636 |

## Substitution floor

Stored costs are lifted when the substitution floor rises. One-character costs are the unmatched share of the ink.

| floor | d→ol | d→e | trailing dot | one wrong letter | all i |
|---|---|---|---|---|---|
| 0.15 | 0.600 | 0.406 | 0.756 | 0.755 | 0.401 |
| 0.30 | 0.560 | 0.406 | 0.756 | 0.755 | 0.401 |
| 0.50 | 0.400 | 0.400 | 0.756 | 0.755 | 0.400 |

## Indel floor

| indel | trailing dot | dropped word `the man` | reasonable `the 0ld man` |
|---|---|---|---|
| 0.4 | 0.771 | 0.684 | 0.782 |
| 0.6 | 0.756 | 0.625 | 0.782 |
| 0.8 | 0.742 | 0.567 | 0.782 |
| 1.0 | 0.727 | 0.509 | 0.782 |
