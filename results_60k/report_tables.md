# Results tables

## FID / KID / IS vs held-out test photos

| Model | Category | Real n | Generated n | FID ↓ | KID ↓ | IS ↑ |
|---|---|---|---|---|---|---|
| unconditional | overall | 307 | 307 | 85.719 | 0.0057 ± 0.0048 | 4.76 ± 0.74 |
| conditional | overall | 307 | 307 | 76.173 | 0.0014 ± 0.0030 | 4.50 ± 0.52 |
| conditional | airplane | 94 | 94 | 80.905 | 0.0049 ± 0.0044 | 1.72 ± 0.31 |
| conditional | bicycle | 45 | 45 | 186.218 | 0.0182 ± 0.0027 | 2.02 ± 0.33 |
| conditional | boat | 39 | 39 | 144.685 | 0.0076 ± 0.0000 | 2.01 ± 0.31 |
| conditional | car | 60 | 60 | 134.250 | 0.0079 ± 0.0026 | 2.09 ± 0.41 |
| conditional | motorbike | 69 | 69 | 106.798 | 0.0061 ± 0.0027 | 1.90 ± 0.23 |
| real_train | overall | 307 | 307 | 66.543 | 0.0006 ± 0.0039 | 4.83 ± 0.64 |

## FID / KID / IS vs all real photos (train + test)

| Model | Category | Real n | Generated n | FID ↓ | KID ↓ | IS ↑ |
|---|---|---|---|---|---|---|
| unconditional | overall | 1539 | 1539 | 36.292 | 0.0072 ± 0.0034 | 5.41 ± 0.29 |
| conditional | overall | 1539 | 1539 | 28.553 | 0.0033 ± 0.0019 | 5.54 ± 0.31 |
| conditional | airplane | 472 | 472 | 35.434 | 0.0022 ± 0.0013 | 2.15 ± 0.14 |
| conditional | bicycle | 224 | 224 | 111.399 | 0.0276 ± 0.0054 | 3.02 ± 0.32 |
| conditional | boat | 196 | 196 | 70.831 | 0.0075 ± 0.0026 | 3.25 ± 0.52 |
| conditional | car | 301 | 301 | 63.647 | 0.0084 ± 0.0019 | 2.62 ± 0.38 |
| conditional | motorbike | 346 | 346 | 50.188 | 0.0061 ± 0.0023 | 2.48 ± 0.30 |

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
| airplane | 630 | 31.5% | 30.7% | 0.98 |
| bicycle | 445 | 22.2% | 14.5% | 0.96 |
| boat | 300 | 15.0% | 12.7% | 0.93 |
| car | 279 | 14.0% | 19.6% | 0.95 |
| motorbike | 346 | 17.3% | 22.5% | 0.97 |

Normalised entropy of category histogram: 0.970 (1 = all five equally often). Total-variation distance to training shares: 0.108. Low-confidence (< 0.5) samples: 0.5%.

## Conditional model: is the requested category produced? (confusion matrix)

| intended \ predicted | airplane | bicycle | boat | car | motorbike | accuracy |
|---|---|---|---|---|---|---|
| airplane | 499 | 0 | 1 | 0 | 0 | 99.8% |
| bicycle | 0 | 493 | 6 | 0 | 1 | 98.6% |
| boat | 1 | 0 | 499 | 0 | 0 | 99.8% |
| car | 9 | 2 | 19 | 470 | 0 | 94.0% |
| motorbike | 1 | 23 | 7 | 0 | 469 | 93.8% |

Overall controllability (classifier agrees with requested label): 97.2%. Mean probability of the requested category: 0.965.

## Memorisation and diversity (unconditional, RMS pixel distance)

| Group | Gen → train NN (median) | Test → train NN (median) | Gen closer than any test | Pairwise: generated | Pairwise: training |
|---|---|---|---|---|---|
| overall | 0.1143 | 0.1620 | 6.8% | 0.2562 | 0.2839 |

## Memorisation and diversity (conditional, RMS pixel distance)

| Group | Gen → train NN (median) | Test → train NN (median) | Gen closer than any test | Pairwise: generated | Pairwise: training |
|---|---|---|---|---|---|
| overall | 0.1163 | 0.1620 | 6.8% | 0.2690 | 0.2839 |
| airplane | 0.0873 | 0.1025 | 14.8% | 0.2061 | 0.2181 |
| bicycle | 0.1233 | 0.1749 | 2.6% | 0.2387 | 0.2769 |
| boat | 0.1094 | 0.1615 | 7.8% | 0.2657 | 0.2912 |
| car | 0.1334 | 0.1822 | 3.6% | 0.2651 | 0.2942 |
| motorbike | 0.1293 | 0.1813 | 5.2% | 0.2853 | 0.3063 |

## Training loss

![loss curves](loss_curves.png)
