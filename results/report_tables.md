# Results tables

## FID / KID / IS vs held-out test photos

| Model | Category | Real n | Generated n | FID ↓ | KID ↓ | IS ↑ |
|---|---|---|---|---|---|---|
| unconditional | overall | 307 | 307 | 79.623 | 0.0027 ± 0.0035 | 4.93 ± 0.86 |
| conditional | overall | 307 | 307 | 70.600 | 0.0003 ± 0.0032 | 4.41 ± 0.51 |
| conditional | airplane | 94 | 94 | 78.176 | 0.0010 ± 0.0028 | 1.74 ± 0.21 |
| conditional | bicycle | 45 | 45 | 172.554 | 0.0071 ± 0.0023 | 2.07 ± 0.29 |
| conditional | boat | 39 | 39 | 130.814 | 0.0001 ± 0.0000 | 2.01 ± 0.28 |
| conditional | car | 60 | 60 | 122.168 | 0.0048 ± 0.0021 | 1.94 ± 0.35 |
| conditional | motorbike | 69 | 69 | 99.160 | 0.0070 ± 0.0034 | 1.97 ± 0.23 |
| real_train | overall | 307 | 307 | 66.543 | 0.0006 ± 0.0039 | 4.83 ± 0.64 |

## FID / KID / IS vs all real photos (train + test)

| Model | Category | Real n | Generated n | FID ↓ | KID ↓ | IS ↑ |
|---|---|---|---|---|---|---|
| unconditional | overall | 1539 | 1539 | 27.941 | 0.0036 ± 0.0022 | 5.55 ± 0.39 |
| conditional | overall | 1539 | 1539 | 22.099 | 0.0012 ± 0.0015 | 5.53 ± 0.41 |
| conditional | airplane | 472 | 472 | 31.603 | 0.0013 ± 0.0011 | 2.17 ± 0.21 |
| conditional | bicycle | 224 | 224 | 80.400 | 0.0078 ± 0.0028 | 2.86 ± 0.45 |
| conditional | boat | 196 | 196 | 60.868 | 0.0042 ± 0.0021 | 3.36 ± 0.45 |
| conditional | car | 301 | 301 | 52.779 | 0.0025 ± 0.0013 | 2.79 ± 0.42 |
| conditional | motorbike | 346 | 346 | 40.638 | 0.0041 ± 0.0022 | 2.36 ± 0.11 |

## Classifier sanity check (real held-out photos)

| Category | Accuracy |
|---|---|
| airplane | 100.0% |
| bicycle | 91.1% |
| boat | 84.6% |
| car | 96.7% |
| motorbike | 92.8% |
| **overall** | 94.5% |

## Unconditional model: which categories does it generate?

| Category | Generated count | Generated share | Training share | Mean confidence |
|---|---|---|---|---|
| airplane | 689 | 34.4% | 30.7% | 0.99 |
| bicycle | 348 | 17.4% | 14.5% | 0.97 |
| boat | 303 | 15.2% | 12.7% | 0.95 |
| car | 277 | 13.9% | 19.6% | 0.97 |
| motorbike | 383 | 19.1% | 22.5% | 0.99 |

Normalised entropy of category histogram: 0.962 (1 = all five equally often). Total-variation distance to training shares: 0.090. Low-confidence (< 0.5) samples: 0.7%.

## Conditional model: is the requested category produced? (confusion matrix)

| intended \ predicted | airplane | bicycle | boat | car | motorbike | accuracy |
|---|---|---|---|---|---|---|
| airplane | 500 | 0 | 0 | 0 | 0 | 100.0% |
| bicycle | 0 | 494 | 4 | 1 | 1 | 98.8% |
| boat | 0 | 0 | 500 | 0 | 0 | 100.0% |
| car | 5 | 4 | 15 | 476 | 0 | 95.2% |
| motorbike | 0 | 6 | 2 | 0 | 492 | 98.4% |

Overall controllability (classifier agrees with requested label): 98.5%. Mean probability of the requested category: 0.980.

## Memorisation and diversity (unconditional, RMS pixel distance)

| Group | Gen → train NN (median) | Test → train NN (median) | Gen closer than any test | Pairwise: generated | Pairwise: training |
|---|---|---|---|---|---|
| overall | 0.1014 | 0.1620 | 19.4% | 0.2645 | 0.2839 |

## Memorisation and diversity (conditional, RMS pixel distance)

| Group | Gen → train NN (median) | Test → train NN (median) | Gen closer than any test | Pairwise: generated | Pairwise: training |
|---|---|---|---|---|---|
| overall | 0.1050 | 0.1620 | 23.2% | 0.2840 | 0.2839 |
| airplane | 0.0817 | 0.1025 | 28.8% | 0.2131 | 0.2181 |
| bicycle | 0.1133 | 0.1749 | 20.4% | 0.2554 | 0.2769 |
| boat | 0.1006 | 0.1615 | 23.8% | 0.2756 | 0.2912 |
| car | 0.1260 | 0.1822 | 17.8% | 0.2813 | 0.2942 |
| motorbike | 0.1192 | 0.1813 | 25.4% | 0.2987 | 0.3063 |

## Checkpoint sweep: quality vs copying over training (vs held-out test photos)

| Model | Iteration | n | FID ↓ | KID ↓ | Copy rate ↓ | Gen → train NN (median) | Category entropy | Controllability |
|---|---|---|---|---|---|---|---|---|
| conditional | 40k | 500 | 80.044 | 0.0107 | 0.6% | 0.1385 | – | 95.4% |
| conditional | 50k | 500 | 73.799 | 0.0057 | 3.0% | 0.1234 | – | 95.8% |
| conditional | 60k | 500 | 71.252 | 0.0044 | 7.6% | 0.1186 | – | 97.4% |
| conditional | 70k | 500 | 69.765 | 0.0032 | 10.8% | 0.1173 | – | 97.4% |
| conditional | 80k | 500 | 69.779 | 0.0031 | 16.0% | 0.1147 | – | 97.8% |
| conditional | 90k | 500 | 68.634 | 0.0022 | 17.6% | 0.1134 | – | 99.0% |
| conditional | 100k | 500 | 67.483 | 0.0018 | 20.4% | 0.1094 | – | 99.0% |
| unconditional | 40k | 500 | 97.951 | 0.0252 | 0.4% | 0.1472 | 0.9487 | – |
| unconditional | 50k | 500 | 82.061 | 0.0096 | 4.0% | 0.1266 | 0.9617 | – |
| unconditional | 60k | 500 | 78.814 | 0.0069 | 5.2% | 0.1177 | 0.9645 | – |
| unconditional | 70k | 500 | 75.362 | 0.0042 | 9.8% | 0.1123 | 0.9603 | – |
| unconditional | 80k | 500 | 73.246 | 0.0031 | 11.6% | 0.1087 | 0.9664 | – |
| unconditional | 90k | 500 | 71.503 | 0.0027 | 15.4% | 0.1037 | 0.9666 | – |
| unconditional | 100k | 500 | 70.710 | 0.0027 | 17.8% | 0.0984 | 0.9634 | – |

Test → train NN median (real baseline): 0.1620.
