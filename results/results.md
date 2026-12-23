# Results

Dev: one run on `tune_val` after epoch 10.

CV: mean +/- std over 10 runs. Macro-F1 to 3 decimals, median error in km.

## Development

### Stage 1: augmentation (336 px, Macro-F1)

| Encoder | A0 | A1 | A2 |
|---|---:|---:|---:|
| EfficientNetV2-S | 0.432 | 0.482 | 0.506 |
| DeiT3-S | 0.425 | 0.476 | 0.491 |

### Stage 2: screening (country-only, A2, Macro-F1 / median km)

| Encoder | Family | 224 px | 336 px | 448 px |
|---|---|---:|---:|---:|
| EfficientNetV2-S | CNN | 0.440 / 558 | 0.506 / 428 | 0.531 / 398 |
| ResNet50 | CNN | 0.403 / 627 | 0.456 / 517 | 0.469 / 487 |
| ConvNeXt-T | CNN | 0.496 / 446 | 0.533 / 400 | 0.557 / 380 |
| Swin-T | Transformer | 0.479 / 486 | 0.506 / 433 | 0.525 / 405 |
| PVTv2-B2 | Transformer | 0.485 / 463 | 0.518 / 419 | 0.537 / 397 |
| DeiT3-S | Transformer | 0.469 / 496 | 0.491 / 459 | 0.504 / 426 |

Selected: CNN = ConvNeXt-T, Transformer = PVTv2-B2, multi-task encoder = ConvNeXt-T.

### ResNet50 learning rate (336 px)

| LR | Macro-F1 | Median km | Train accuracy |
|---|---:|---:|---:|
| 1e-4 | 0.456 | 517 | 0.677 |
| 3e-4 | 0.506 | 432 | 0.878 |

### Lambda (336 px, Macro-F1 / median km)

| Variant | ConvNeXt-T | PVTv2-B2 |
|---|---:|---:|
| country-only | 0.533 / 400 | 0.518 / 419 |
| coordinates-only | 0.300 / 610 | 0.362 / 555 |
| lambda 0.1 | 0.531 / 599 | 0.518 / 636 |
| lambda 0.3 | 0.535 / 572 | 0.522 / 587 |
| lambda 1 | 0.524 / 547 | 0.522 / 552 |
| lambda 3 | 0.508 / 549 | 0.512 / 539 |

Selected lambda: 1 (mean rank of Macro-F1 and median km, tie between 0.3 and 1 goes to 1).
ResNet50 uses LR 3e-4 in CV.

## Cross-validation

### RQ2: encoders (country-only, 336 px)

| Encoder | Family | Macro-F1 | Median km | GPU |
|---|---|---:|---:|---|
| EfficientNetV2-S | CNN | | | |
| ResNet50 | CNN | | | |
| ConvNeXt-T | CNN | 0.570 +/- 0.010 | 382 +/- 10 | RTX 5070 |
| Swin-T | Transformer | | | |
| PVTv2-B2 | Transformer | 0.563 +/- 0.016 | 388 +/- 13 | RTX 5070 |
| DeiT3-S | Transformer | | | |

Tests:

### RQ1: tasks (ConvNeXt-T, 336 px)

| Variant | Macro-F1 | Median km |
|---|---:|---:|
| country-only | 0.570 +/- 0.010 | 382 +/- 10 |
| coordinates-only | 0.397 +/- 0.011 | 483 +/- 20 |
| multi-task | 0.567 +/- 0.011 | 466 +/- 18 |

Tests:

### RQ3: resolution

| Model | Size | Macro-F1 | Median km | Train img/s | Peak GPU GB |
|---|---|---:|---:|---:|---:|
| ConvNeXt-T country-only | 224 | 0.528 +/- 0.011 | 415 +/- 10 | 565 | 1.98 |
| | 336 | 0.570 +/- 0.010 | 382 +/- 10 | 298 | 3.75 |
| | 448 | 0.596 +/- 0.011 | 367 +/- 12 | 161 | 6.22 |
| PVTv2-B2 country-only | 224 | 0.521 +/- 0.012 | 422 +/- 11 | 381 | 2.58 |
| | 336 | 0.563 +/- 0.016 | 388 +/- 13 | 228 | 5.19 |
| | 448 | 0.585 +/- 0.014 | 375 +/- 13 | 130 | 8.78 |
| ConvNeXt-T multi-task | 224 | 0.527 +/- 0.011 | 496 +/- 18 | 546 | 1.98 |
| | 336 | 0.567 +/- 0.011 | 466 +/- 18 | 292 | 3.75 |
| | 448 | 0.592 +/- 0.011 | 457 +/- 19 | 161 | 6.22 |

Tests:

### RQ4: errors

-
