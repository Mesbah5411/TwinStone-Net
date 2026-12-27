# TwinStone-Net

Code, trained weights, slice lists, analysis plan and predictions for the manuscript
"Counterfactual stone twins for auditable kidney stone detection on multicenter computed tomography"
by Md. Mesbahuddin Hasib and Md. Farukuzzaman Faruk, Department of Computer Science & Engineering,
Rajshahi University of Engineering & Technology (RUET), Bangladesh.

TwinStone-Net finds kidney stones on single axial CT slices without contrast medium. It learns from pairs of images that
differ only in an inserted stone, and the same kind of pairs measures the smallest stone that a network can find.

**For research only. This is not a medical device.** It must not be used on contrast-enhanced scans.

![Study design](docs/study_design.png)

## Main result

All networks were trained on slices of the hospitals Faruq and Mercy with the same protocol and tested on 1,876 slices of a third hospital, Rania.
Each row is the average of five networks. FP, false positives; FN, missed stone slices.

| System | FP | FN | Accuracy (%) | F1 (%) | AUC | Inserted 2-pixel stones found (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TwinStone-Net l (main result)** | 3 | 10 | 99.31 | 99.30 | 0.9991 | 99.9 |
| TwinStone-Net m | 8 | 11 | 98.99 | 98.97 | 0.9977 | 99.4 |
| TwinStone-Net s | 28 | 15 | 97.71 | 97.70 | 0.9934 | 99.7 |
| ResNet-50, whole slice | 3 | 29 | 98.29 | 98.25 | 0.9937 | 11.2 |
| Swin-Tiny, whole slice | 0 | 38 | 97.97 | 97.91 | 0.9945 | 18.3 |
| MobileNetV2, whole slice | 8 | 36 | 97.65 | 97.59 | 0.9881 | 10.6 |
| ConvNeXt-Tiny, whole slice | 3 | 59 | 96.70 | 96.56 | 0.9961 | 9.1 |
| ConvNeXt-Tiny, kidney windows | 23 | 10 | 98.24 | 98.23 | 0.9944 | 70.8 |

The last column comes from stone-free slices of Faruq and Mercy with artificial stones of a generator that was never used in training.
All twelve standard networks, intervals and P values are in `results/analysis/`.

![Detection limit](docs/detection_limit.png)

## Contents

| Folder | Content |
| --- | --- |
| `code/prepare_data.py` | Rebuilds the prepared data from the public collection and checks every file. Start here |
| `code/data_lists/` | Every original slice, whether it was used and why not, its fold, and the patient numbers that belong to one person |
| `code/twinstone_net/` | The network (`model.py`), twins and folds (`data.py`), training and locked test (`train.py`), tables (`evaluate.py`), weights and predictions (`runs/`) |
| `code/kidney_detector/` | The kidney detector: scripts, kidney boxes, weights |
| `code/experiments/` | Standard networks, detection limit test, statistics, and `ANALYSIS_PLAN.md` with all later additions |
| `results/` | Predictions and statistics behind the tables and figures |
| `docs/` | The two pictures of this page |

No CT image is part of this repository.

## Weights

The repository holds the weights of the main result: the five networks of size l (`code/twinstone_net/runs/main/l_full_fold0` to `fold4`) and
the two kidney detectors. All other weights are attached to the [release v1.0](../../releases/tag/v1.0) as two zip files. Unpack them in the top folder of the repository:

| File | Content |
| --- | --- |
| `weights_twinstone_other.zip` | Sizes s and m, the ablation study, the other divisions of the data, the repeated training |
| `weights_standard_networks.zip` | The twelve standard networks |

## Reproduce the main result

1. Clone this repository, install Python 3.10 and run `pip install -r code/requirements.txt` (PyTorch with CUDA as noted in that file).
2. Download the collection from Mendeley Data, https://doi.org/10.17632/fwhytt5mzd.2 (CC BY 4.0). Only the folder `Original` is needed.
3. Run in `code/`: `python prepare_data.py --originals "<folder>/Original"`. It reports whether the kidney windows are identical to those of the paper.
4. Run in `code/twinstone_net/`: `python train.py test`, then `python evaluate.py`.
   Expected on Rania: 3 false positives and 10 false negatives in 1,876 slices.

Training from the start: `python train.py main`, `python train.py choose`, `python train.py test`. Finished folds are skipped, so
remove `runs/` first. One fold of size l takes about 10 minutes on the graphics card named in `requirements.txt`.
`runs/locked.json` holds hash values of `data.py`, `model.py` and `train.py`. For this reason these files were not changed, not
even an old folder name in `data.py`, which `prepare_data.py` replaces.

## Experiments (`code/experiments/`)

| Script | Part of the paper |
| --- | --- |
| `baselines.py`, `external.py` | Twelve standard networks, all systems on Rania |
| `detection_limit.py` | Inserted stones of known size, two generators. New networks can be added in `systems.py` |
| `stone_contrast.py` | Inserted stones sorted by the contrast they reach, from the saved answers |
| `reading.py` | Second reading of 70 slices by two radiologists (joint answers in `results/reading/answers.csv`) |
| `analysis.py` | Intervals, P values, person groups, unaffected slices, same person with and without a stone, single networks |
| `persons.py` | Patient numbers that belong to one person; comparison of all images between hospitals |
| `removed_slices.py` | The 102 slices of Rania that the audit had removed |
| `learning_curves.py`, `repeat.py` | Repeated training of the main network, and its result on Rania |
| `light_detector.py`, `cost.py` | Smaller kidney detector, weights, operations, time |
| `bangladesh.py` | False alarms on contrast-enhanced images. Set the environment variable `BANGLADESH_CT` to the folder of that collection |
| `image_sizes.py`, `dataset_counts.py` | Numbers of the data section |
| `seeds.py`, `tuning.py` | Prepared but **not carried out** (Amendment 6 of the plan). There are no results of them |

`crop_all.py` of the kidney detector reads the environment variable `KIDNEY_ORIGINALS` (the folder `Original`).

## Known limits

- All networks were trained with one seed (42). The main network was trained twice with this seed; the standard networks were not tuned.
- The development folds kept linked patient numbers together, but a later search found further numbers of the same persons
  (`data_lists/person_groups.csv`). Use these person groups for new splits of the collection.
- The labels "stone" and "no stone" are those of the public collection. In a second reading, two radiologists disagreed with some of them, above all in slices
  that the network had also classified differently. The 70 slices were selected by the errors of the network, so do not use the answers to estimate the label quality. The kidney boxes were drafted by a model and checked by a person who is not a radiologist.

## Data and citation

The CT slices are **not** part of this repository. They come from the public collection of Abdalla et al. (CC BY 4.0). Please cite both the
article and the data when you use the lists, labels, boxes or predictions of this repository:

```bibtex
@article{abdalla2025,
  author  = {Abdalla, Peshraw Ahmed and Shakor, Muhammad Y. and Ameen, Aso Khaleel and Mahmood, Bander Sidiq and Hama, Nawzad Rasul},
  title   = {Kidney stone detection via axial {CT} imaging: a dataset for {AI} and deep learning applications},
  journal = {Data Brief}, volume = {59}, pages = {111446}, year = {2025}, doi = {10.1016/j.dib.2025.111446}
}
@misc{dataset2025,
  author = {Abdalla, Peshraw Ahmed and Mahmood, Bander Sidiq and Hama, Nawzad Rasul},
  title  = {Axial {CT} imaging dataset for {AI}-powered kidney stone detection: a resource for deep learning research},
  publisher = {Mendeley Data}, version = {2}, year = {2025}, doi = {10.17632/fwhytt5mzd.2}
}
```

To cite this code, use the button "Cite this repository" (file `CITATION.cff`). The manuscript has not been published yet.

## License

The code and the weights are released under the [GNU AGPL-3.0](LICENSE), because the kidney detector is built with Ultralytics YOLO, which has this
license. The slice lists, labels and predictions are derived from the collection above, which is under CC BY 4.0.
