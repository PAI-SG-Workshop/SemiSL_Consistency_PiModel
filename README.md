# SemiSL_Consistency_PiModel

**Pi-Model semi-supervised classification on Crop36 (FashionLetters36), 10 % labels - PAI-SG SemiSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. Track C of the semi-supervised Wave 3
comparison in [SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36), next to the Wave 2 methods in
[SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36) (supervised, Pseudo-Label, Mean Teacher,
FixMatch, FlexMatch).

## Method

Pi-Model (Laine & Aila 2017). Consistency between two stochastic views: MSE between the softmax outputs of two independent weak views of each unlabeled crop (the first view's output detached), weight 10, ramped up linearly over the first 40 % of the steps; unlabeled batch = labeled batch (uratio 1). `[Unified]` two weak views as in the paper (USB feeds a strong view). The unlabeled forwards keep the BN running statistics unchanged (USB bn_controller).

**Common setup** (identical for the seven Track C repositories and the Wave 2 runs). Crop36 = FashionLetters36 object
crops, 36 classes, 26,716 train / 6,699 test, 96 x 96 grayscale repeated to 3 channels. Labeled = the crops of the
labeled images of the 10 % image split of [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36)
(410 images, 2,653 crops; lists in `splits/`); unlabeled = all train crops, labels never read. ResNet-18 from scratch,
SGD lr 0.03, momentum 0.9, nesterov, weight decay 5e-4, cosine schedule, labeled batch 64, 10k steps, fp32, seed 777
(Microsoft USB classic_cv defaults). Weak augmentation: random translation +-12.5 % (no flip: letters are not
mirror-invariant); strong: + RandAugment and Cutout. Test top-1 of the online model and of the EMA model (0.999) after
the last step.

## Results (Crop36 test top-1)

| Method | top-1 online | top-1 EMA | macro F1 online | minutes (RTX 4070 Laptop) |
| --- | --- | --- | --- | --- |
| **Pi-Model** (this repository) | 0.898 | 0.873 | 0.897 | 7 |
| Wave 2 supervised (labeled only) | - | 0.873 | - | - |
| Wave 2 FixMatch | - | 0.919 | - | - |
| Wave 2 FlexMatch | - | 0.913 | - | - |

| step | 1k | 2k | 3k | 4k | 5k | 6k | 7k | 8k | 9k | 10k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EMA top-1 | 0.040 | 0.835 | 0.815 | 0.808 | 0.736 | 0.781 | 0.794 | 0.768 | 0.848 | 0.873 |

One run (seed 777): it shows that the method works in this setting; it is not a ranking against the other methods.
All seven Track C methods side by side:
[SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36).

## Run

```bash
python code/make_label_splits.py          # nested labeled splits (needs FL36 at ~/SSL_Wave1/datasets)
python code/semisl_cls.py --method pimodel --ratio p10 --init scratch --tag cls_p10_pimodel_scratch --out ~/SSL_Wave3
python code/semisl_cls.py --method pimodel --ratio p01 --init scratch --tag smoke --smoke --out ~/SSL_Wave3   # CPU check
python code/wave3_tests.py C              # unit tests of the Track C losses (CPU)
```

Crop36 is built by `prep_ssl_data.py` of [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36).
`code/semisl_cls.py` is the shared file of Waves 2 and 3 (all twelve methods, `--method`); `results/cls/` has the
result JSON (EMA curve, pseudo-label mask and accuracy diagnostics - true labels read for the log only) and the log
of the run. Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (USB MIT notice in `licenses/`).
