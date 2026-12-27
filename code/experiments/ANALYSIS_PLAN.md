# Plan for the added experiments (written 25 December 2026, before any of them was run)

The primary result does not change: TwinStone-Net, size l, five fold networks averaged, settings locked
in twinstone_net/runs/locked.json on 24 December 2026. Nothing below may replace it.

Everything here was planned after the primary Rania result was known. The paper says so.
All results are reported, including the ones that go against TwinStone-Net.

1. **Baselines, same folds and same training budget** (baselines.py)
   - Whole slice at 448 x 448: MobileNetV2, MobileNetV3-Large, EfficientNet-B0, DenseNet-121, ResNet-50,
     EfficientNetV2-S, ConvNeXt-Tiny, Swin-Tiny.
   - The same two enlarged kidney windows that TwinStone-Net gets: MobileNetV3-Large, EfficientNet-B0,
     ResNet-50, ConvNeXt-Tiny.
   - Same patient-grouped FA/ME folds, sampler, number of steps, optimiser, learning rates, grey-level and
     geometric augmentation, weight averaging. No tuning for any of them, and none for TwinStone-Net either.
   - Temperature and cut-off of each baseline come from its own held-out FA/ME folds, by the same function.
2. **External scoring** (external.py): every baseline, sizes s and m, and every ablation variant on Rania,
   once, five fold networks averaged, and also each single network.
3. **Detection limit** (detection_limit.py): inserted stones of 2, 3, 4, 5, 8 and 32 pixels in held-out FA/ME slices
   without stones. Because TwinStone-Net was trained with the same stone generator, a second generator with
   another shape, edge and brightness rule, never used in training, is tested too.
4. **Pointing test**: does the strongest point of the evidence map fall on the inserted stone?
5. **Light configuration**: size s with the nano version of the kidney detector, trained on the same boxes.
6. **Cost**: weights, multiply-accumulate operations, and time per slice, with and without the kidney detector.

## Amendment 1 (25 December 2026, 00:40, before any image of the Bangladesh set was scored by any system)

7. **Second outside set** (bangladesh.py): the public Bangladesh kidney CT set (Islam et al. 2022, CC BY 4.0).
   - Looking at 48 "Stone" and 48 "Normal" thumbnails (no scoring) showed that the Normal images are contrast-enhanced
     and the Stone images are not. The two classes therefore differ in the scan type as well as in the stone, and an
     accuracy or AUC on this set cannot be read as stone detection. It is used as two separate tests:
     (a) sensitivity on axial Stone images (unenhanced, the intended use), and
     (b) false-alarm rate on axial Normal images (contrast-enhanced, outside the intended use, a stress test).
   - Axial images only, chosen by geometry before scoring: the body window (data.body_window) is wider than 1.1 times its height.
   - Exact copies (same file content) are counted once. Cyst and Tumor images are not used, because stones in them are not labelled.
   - Every image is resized so that its body width equals the median body width of the FA/ME slices (677 pixels),
     because the kidney windows are cut at a fixed number of pixels. No labels are used for this.
   - Same kidney detector, same five fold networks, same cut-offs as for Rania. Nothing is tuned on this set.
   - No patient numbers are given, so no patient-level interval can be computed. This is said in the paper.
8. **Statistics on Rania**: intervals and differences by drawing linked patient groups (2,000 draws, seed 0). P values for the
   difference in accuracy to each standard network come from swapping the two systems' answers per linked patient group
   (10,000 swaps, two-sided), with Holm's correction over the 12 standard networks.

## Amendment 2 (26 December 2026, 12:39, before any network below was trained and before any slice below was scored)

Written after all results above were known, to answer questions that a critical reader would ask. The primary result stays the
locked network of seed 42. Every result below is reported, whatever it is, and none may replace the primary result.

9. **Two more seeds** (seeds.py): seeds 43 and 44, with the folds of seed 42 kept, so that only the start values of the new
   layers, the order of the slices and the random changes differ. In this order: (a) size l, full, and size l without twins;
   (b) the two standard networks with the smallest corrected difference to size l or the fewest errors: ResNet-50 on whole slices and ConvNeXt-Tiny on
   kidney windows; (c) the two variants with fewer errors on Rania than the full network: no enlargement and average pooling.
   - Per system and seed: errors on the held-out folds, errors and AUC on Rania (average of the five fold networks, settings
     from its own held-out folds), share of inserted stones found and false alarms, by the same code as before.
   - Comparison with the full network: difference in accuracy on Rania, averaged over the three seeds, with an interval from
     2,000 draws of linked patient groups, and a two-sided P value from 10,000 swaps of the two systems' answers (of all three
     seeds together) per linked group. Five comparisons, Holm's correction.
10. **Removed slices of Rania** (removed_slices.py): the 102 slices that were left out because their patient number is a further
   number of a linked group are scored once by the locked network. Reported: errors on the 102, and on all 1,978.

## Amendment 3 (26 December 2026, 12:43, before anything below was trained or computed)

While the list of removed slices was prepared, we found that three linked groups of Mercy and two of Rania are connected with each
other through slices of patient numbers that had been removed (P080 and P091, P074 and P093; P198 and P200). In the folds of the
development hospitals, P080 (fold 4, 34 slices) and P093 (fold 1, 53 slices) were therefore not in the fold of the group of P094 (fold 2).

11. **Corrected folds** (seeds.py): P080 and P093 are moved to fold 2. The training slices change for the networks of folds 1, 2 and 4 only.
   These three are trained again (size l, full, seed 42), the other two stay. Reported next to the primary result: errors on the held-out folds and on Rania.
12. **Corrected groups in the statistics**: intervals and P values of the comparison on Rania are computed again with the two connected
   groups as one. The planned analysis with the original groups stays in the tables, and any change of a conclusion is reported.

## Amendment 4 (26 December 2026, 12:52, before any network of this point was trained)

13. **Tuned standard networks** (tuning.py): no standard network was tuned, so a better recipe might exist for them. For the two
   strongest ones, ResNet-50 on whole slices and ConvNeXt-Tiny on kidney windows, four further recipes are trained on the five
   development folds (seed 42): learning rates times 0.3, learning rates times 3, 12 epochs, and 48 epochs. Everything else stays.
   - Choice: the recipe (of five, the first one included) with the lowest log-loss on the held-out development folds after the
     temperature fit. Rania is not used for the choice, and only the chosen recipe is scored on Rania and with inserted stones.
   - TwinStone-Net gets no such tuning, so this comparison favours the standard networks.
   - Reported, whatever it is: held-out errors and log-loss of all recipes, errors on Rania of the chosen one, and its difference in accuracy to the
     locked network with interval and P value as in point 8 (two comparisons, Holm's correction).
   - If a tuned network makes fewer errors on Rania than TwinStone-Net, the abstract and the conclusion will say so.

## Amendment 5 (26 December 2026, 13:00, before any network of this point was trained)

Points 9 and 11 had been started (one network, seed 43, fold 0, never scored) when a new check of the images showed that the linked groups are
incomplete. That run was stopped and deleted. Points 9, 11, 12 and 13 are replaced by the following.

14. **Person groups** (persons.py): for all pairs of patient numbers of one hospital, the most similar slices were aligned and compared.
   Pairs from different hospitals gave the reference: the highest likeness among them was 0.635. The limit was set at 0.65 after looking at the
   pictures around it (0.651 the same person, 0.633 two persons) and before any result was computed with it. It gives 30 further links. The 187 used
   patient numbers form 135 person groups, not 162. In 21 groups, stone-free slices and slices with a stone of one person are filed under different numbers.
   - No image of Rania resembles an image of Faruq or Mercy, so the outside test is not affected. In the development folds, 388 of 1,229 slices
     had been held out while another number of the same person was in the training part.
   - Already seen when this was written: errors of all systems on the 841 unaffected held-out slices, and on Rania with temperature and cut-off
     fitted on these slices only (TwinStone-Net l: 12 errors, standard networks: 27 to 62).
   - Intervals and P values on Rania are computed again with person groups. The planned analysis with the original groups stays in the main table,
     and any change of a conclusion is reported.
15. **Three seeds on corrected folds** (seeds.py): five new folds of person groups (same function, seed 42). Trained on them with seeds 42, 43 and 44:
   (a) size l, full, and size l without twins; (b) ResNet-50 on whole slices and ConvNeXt-Tiny on kidney windows; (c) no enlargement and average pooling.
   Reported per system and seed: errors on held-out folds and on Rania, inserted stones, false alarms. Comparison with the full network over
   the three seeds as in point 9, with person groups.
16. **Tuning** (tuning.py): as in point 13, on the corrected folds. The first recipe is the run of seed 42 of point 15.
17. **Same person with and without a stone**: the person groups of Rania that hold both classes are a natural test, because the person and the scan are the same.
   Errors of every system in these groups are reported.
18. **Five folds over all hospitals** (seeds.py): the row "linked patients together" is trained again with person groups (size l, seed 42).

## Amendment 6 (26 December 2026, 13:10)

The authors decided not to train any network again. The run of point 15 was stopped in its first network (seed 42, fold 0, epoch 11 of 24).
No network of points 9, 11, 13, 15, 16 and 18 was finished, none was scored, and no result of them exists. seeds.py and tuning.py stay in
the folder as they were prepared. The paper states as limitations that every network was trained with one seed, that the standard networks
were not tuned, and that the development folds split some persons. Points 10, 12 (as replaced by 14), 14 and 17 were carried out.

Added instead, from saved scores only:

19. **Single networks**: errors on Rania of each of the five fold networks of every system. The five networks of a system differ in their
   training slices, not in their seed. The errors had been seen when this point was written.
20. **Five folds over all hospitals, unaffected slices**: errors on the slices of persons whose slices all lie in one fold. Not yet seen when this was written.

## Amendment 7 (26 December 2026, 13:20, before the repeated networks were applied to any slice of Rania)

21. **Repeated training on the outside hospital** (repeat.py): size l was trained completely twice with the same code, folds, settings and seed: the
   released networks (24 December) and the repetition for the learning curves (25 December). The average of the five repeated networks is
   applied once to Rania, with temperature and cut-off from its own held-out folds, as for every system, and also with the released settings.
   Reported, whatever it is: false positives, false negatives, and the number of slices with the same answer. The released networks stay the primary
   result. Because the seed is the same, this shows whether the result can be reproduced and not how much it changes with the seed.

## Amendment 8 (27 December 2026, written after the results of both points were known)

22. **Second reading by radiologists** (reading.py): 70 slices were chosen on 24 December 2026, directly after the primary result: the 13 errors on
   Rania, the 21 false positives on the held-out folds, one false positive that occurred only when the hospital was left out of training, and 35
   correctly classified slices, in random order. The 2 missed stone slices of the held-out folds were not included. On 27 December two
   radiologists read them together and gave one joint answer per slice, without the labels or the answers of the network. The tables of this
   reading were not planned in advance. The set was selected by the errors of the network, so the answers are not used to correct any accuracy.
23. **Contrast of the inserted stones** (stone_contrast.py): the stones of the detection limit test are made again with the same random numbers and
   the saved answers are sorted by the highest rise of a pixel. Reason: the 2-pixel stones of the training generator were found less often
   than those of the second generator, and this needed an explanation. No network was run or trained.
24. **Calibration and precision**: Brier score and expected calibration error had been computed with the main statistics and are now reported. The
   precision at a share of 5% stone slices is calculated from the sensitivity and specificity.
