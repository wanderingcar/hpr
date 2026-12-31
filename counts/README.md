# Counts per sequence

The scripts compute the tables of the paper and of its supplement with their intervals. They print plain text, and after the tables some numbers that only the text of the paper gives. Some entries of the files hold counts of analyses that the paper does not report.

## Conventions

A pose is correct if its position error is at most 5 m and its rotation error at most 10 degrees. Poses are evaluated before the pose refinement unless a name says `refined`. C counts failures of HLoc that are corrected and E new failures. The net gain is C minus E. A pair of numbers in a list is C and E.

Every list has one entry per sequence, in the order of `sequences`. A name such as `4Seasons old_town/4` gives the original name and a running number. `HoloLens` and `phone` name the device in LaMAR. An entry is null if the method was not run on that sequence. Intervals are 95% percentile intervals from 2,000 bootstrap samples of complete sequences with NumPy generator seed 0. The sequences of a scope are resampled in the order of `sequences` in `main/counts.json`, with the same samples for all methods. This order comes from the original names of the sequences. Another order gives slightly different intervals. A difference is significant if its interval excludes zero. An interval that excludes zero for sequences can include it when sequences that were captured together are resampled jointly, see `main`. `common.py` holds these functions and `layout.py` the titles and column names.

The four datasets are Gangnam B1, Hyundai B1, 360Loc night and 4Seasons. The datasets with timestamps leave out 360Loc, and both B1 datasets are Gangnam B1 and Hyundai B1.

## main

`counts.json`

* `sequences`: queries, correct HLoc poses, `recording`, and how many of the failures of HLoc have a correct cluster pose and a correct cluster or block pose. These two numbers are what an oracle choice among the original candidates, and with the block poses added, would correct. Sequences with the same `recording` were captured together: at the same time, with several cameras or as two views of the same 360-degree frames, or as segments of one longer sequence. One table also gives the intervals when such sequences are resampled jointly.
* `corrected_and_new_failures`: HPR, HPR with other candidate poses or with the previous outputs of HLoc, each term alone, other forms of the image term, other selection rules, and other values of the two parameters. `parameters` gives r and gamma. Except for these last entries, a rule with parameters has them fitted on Gangnam B2.
* `five_seconds`: the same with at least five seconds between images.
* `thresholds`: correct HLoc poses, correct HPR poses, C and E at four thresholds, before and after the refinement. `refined_correct` gives the correct poses with other forms of the image term after the refinement, and `refinement_versions` those with simpler versions of the refinement.
* `after_refinement`: C, E, position errors above 20 m and how many of them are new failures, when every method is refined. The entries are for HLoc, for the rule (PnP inliers + 1)/d and for HPR. C and E refer to the refined HLoc. A query without a pose counts as an error above 20 m.
* `image_quantity_alone`: C and E when poses are ranked by k/n or by the landmark overlap alone, and the new failures whose selected pose predicts at most 100 or 500 landmarks.
* `hloc_with_fewer_images`: correct poses when HLoc solves one PnP problem on all matches of the top 5, 10, 25 or 50 images. `inliers_with_history_term_before_refinement` gives the correct poses of the rule (PnP inliers + 1)/d.
* `image_band`: the two B1 datasets with the matches in one vertical band of the image removed. `known` also leaves out the landmarks projected into the band.

`text.json` holds counts for numbers that only the text gives: position errors above 20 m, HPR failures without a correct candidate, series of consecutive failures, previous outputs cleared every 32 queries, blocks with a majority of references from the true place, failures with a correct pose only from a block and the covisibility clusters of its references, the upper bounds with C and E at 10 m and 20 m, the upper bound after the refinement, what becomes of the position errors above 20 m, the HMM with other settings, the net gain without HLoc errors above 10 km, the refinement with other pixel limits, the LaMAR sequences that were captured together with map images, and parameters fitted on other parts of Gangnam B2. The places of the references are known for seven sequences of 4Seasons and for all sequences of the other three datasets. The entries of the 200 bootstrap samples are samples and not sequences.

`rules.json` compares rules that form the subsets for PnP, with parameters fitted for each rule and with those of HPR. `with_correct_candidate` counts failures with a correct candidate. `pnp_calls_and_pairs` gives the additional PnP calls and the 2D-3D matches summed over them. `other_image_quantities` gives C and E with k/n or with o/d in place of the landmark overlap.

`causes.json` describes the failures of HLoc by the candidate that is correct. Per sequence it counts the failures by the percentage of the 50 retrieved images in the largest covisibility cluster, also for the failures with at least two cluster poses alone, the cases in which only a block pose is correct, and how often a longer RANSAC, ten other seeds and repeated PnP find a correct pose. For the medians it gives the number of failures by value, over the four datasets together.

`maps.json` holds the numbers of images, triangulated points, sequences and queries of every dataset, with the image sizes.

`threshold.json` gives, for the 23 sequences of 4Seasons, the counts named in `columns` when all cluster and block poses are solved at another RANSAC threshold in pixels. HPR keeps its parameters, and `12` is the setting of all other experiments.

`seeds.json` gives, for the 47 sequences of the four datasets, the same counts when all cluster and block poses are solved with another RANSAC seed. HPR keeps its parameters, and `0` is the seed of the main results.

`limits.json` limits three of these rules to 1 to 10 additional PnP calls per query. For blocks of 5 the limit counts blocks, and limit 0 is HPR without block poses. HPR keeps its own parameters at every limit, the other two rules have parameters fitted for them.

## temporal

`counts.json`

* `corrected_and_new_failures`: HPR, its image term alone, HPR without block poses, and the temporal baselines, at the original interval and with a minimum interval between images. MCL and the particle filters on 4Seasons average five runs, so their counts can have decimals. The maximum speed is fitted on Gangnam B2. On 4Seasons the entries named `speed from the other recordings` use a speed chosen on the other sequences, and the HMM named `settings from the other recordings` has its settings chosen in the same way.
* `separate_hololens_cameras`: the HoloLens sequences of LaMAR with each camera as its own sequence. The four cameras of one HoloLens sequence share one entry and stay together in the bootstrap.
* `other_predictions`: HPR with another prediction in place of the median over all pairs of five previous outputs.
* `delayed_outputs`: HPR when each result can be used only after a delay.
* `smoothing`: net gain and change in the number of poses within 5 m for two settings that smooth the HLoc outputs, and for HPR.
* `median_interval_and_distance`: seconds and meters between consecutive images.
* `common_view`: percent of consecutive image pairs with at least 50 inliers at two and at five seconds, and the number of pairs.
* `kalman_filter`: seconds with a position error above 5 m on 4Seasons for a filter updated with the refined poses of HLoc and of HPR.
* `frame_spacing_360loc`: 360Loc night with every q-th frame, for q = 1, 2, 3, 4, 6, 8, 12 and 16. Every q-th frame of a sequence forms one part, which gives q parts, and each part is replayed on its own from an empty history, and every query is counted once. `median_distance_m` gives the median distance between the reference positions of consecutive queries of a part. `corrected_and_new_failures` gives HPR, its image term alone and HPR without block poses at every q, and at q = 1, 2, 4, 8 and 16 also the two HMMs, MCL (five runs, the motion and velocity noise growing with the q images since the previous query) and the maximum-speed constraint with the limit per query kept or multiplied by q (`limit times q`). The upper bound of the original candidates is `with_correct_cluster_pose` in `main/counts.json`.

## frontend

`counts.json` covers NetVLAD retrieval, K = 30, mutual nearest neighbors and LoMa on the two B1 datasets. `columns` names the entries. `missing` counts queries without a pose. `failure_split` divides the failures of HLoc with LightGlue by what corrects them: HLoc with LoMa, HPR with LightGlue, both or neither. The parameters of HPR are the same in all settings.

## windows

`counts.json` covers 36 settings on the same 2,087 queries, one window per sequence, each starting without previous outputs. 24 settings combine retrieval and matchers on the original maps. 12 combine features and matchers on maps rebuilt for these queries. A setting such as `RootSIFT LG/R` names the feature, the matcher of the map and the matcher of the query. LG is LightGlue and R the ratio test. RoMa v2 and UFM-Refine carry their score threshold.

## roma

`counts.json` covers RoMa v2 on all 360Loc night queries, with the same retrieved images, maps and parameters of HPR as SuperPoint and LightGlue in `main`. `confidence_thresholds` names the thresholds of the matcher. For each it gives:

* `no_pose`: queries without a pose.
* `with_correct_candidate`: failures of HLoc with a correct cluster pose, and with a correct cluster or block pose.
* `corrected_and_new_failures`: C and E for both candidate sets, each with the image term alone, with previous HLoc outputs and with previous HPR outputs.
* `above_20_m`: position errors above 20 m. A query without a pose counts as one.
* `correct_before_refinement` and `correct_after_refinement`: correct poses at the four `accuracy_thresholds`.

The table takes the column with LightGlue from `main`.
