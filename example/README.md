# From feature matches to a camera pose

This example localizes one query. It starts from stored image matches, an SfM map in meters and the previous selected centers, and it uses the selection rule and the parameters of the paper. Run the commands in the parent directory.

~~~sh
python3 -IB example/synthetic.py
python3 -IB example/run_demo.py example/synthetic.npz --verify example/synthetic_expected.json > decision.json
~~~

| File | Content |
|---|---|
| `geometry.py` | the method: candidate poses, landmark counts k and n, selection, pose refinement |
| `run_demo.py` | reads one input file, runs the method and explains the decision |
| `from_hloc.py` | makes such an input file from a COLMAP map and HLoc files |
| `synthetic.py` | makes the synthetic input |

## Steps

1. `baseline` solves PnP once per covisibility cluster of the retrieved references, as HLoc does. The pose with the most inliers is the HLoc output.
2. `propose` splits the references, in retrieval order, into consecutive blocks of five and solves PnP on the distinct matches of each block. Fifty references give ten blocks. The candidates are the HLoc output, the block poses in block order and the other cluster poses.
3. `count_landmarks` projects the landmarks seen by the map cameras within 10 m of a candidate. It returns the number n of those inside the image and the number k of these with a match within 12 pixels of the projection, in pixels of the original image. `matched_landmarks` counts M, the distinct landmarks matched to the query by any retrieved reference. It is the same for all candidates.
4. `HPR.choose` selects a candidate from the centers, k, n, M and the previous selected centers, and stores the selected center. The README in `selection_rule` gives the formula.
5. `refine` refines the selected pose and gives the final one. It accepts any pose, and the demo applies it to the HLoc output too. Each round keeps, for every query keypoint, the landmark with the smallest reprojection error if that error is within 12 pixels, and refines the pose on the kept matches of all retrieved references. It stops when the kept matches no longer change, after at most 20 rounds. A result more than 1 m from the starting pose is rejected. Pixels are those of the resized image in which HLoc detects features (longer side 1024). The refined pose does not enter the list of previous outputs.

All PnP runs use seed zero.

## The synthetic query

Two places 30 m apart show the same image patch. At the first place 100 of the 180 projected landmarks have a match within 12 pixels, at the second 74 of 180. In total M = 174 landmarks are matched. The image term alone therefore selects the HLoc output, index 0, at the first place. The five previous centers move toward the second place at constant speed. Their predictions lie 4 cm from the block pose with index 7 and 30 m from index 0, and index 7 is selected. The constructed camera is at (30, 0, 0). The selected pose is 4.3 cm away from it and the final pose 2.3 cm. Two map cameras outside the retrieved list contribute to n only. This is a test of the code and is not part of the evaluation.

## A real query

The two commands in this section need your own files, which are not included. The converter needs h5py. Supply a COLMAP model directory, query keypoints, HLoc matches, the list of image pairs in retrieval order, and a file with the camera and history. The keypoint numbers of the references must match the map, and the map must be in meters.

~~~sh
# with your own map, features, matches and query
python3 -IB example/from_hloc.py sfm_sp_lg features.h5 matches.h5 pairs.txt query.json input.npz
python3 -IB example/run_demo.py input.npz > decision.json
~~~

A minimal query.json for the first query of a sequence:

~~~json
{
  "name": "q.jpg",
  "camera": {"model": "PINHOLE", "width": 640, "height": 480, "params": [500, 500, 320, 240]},
  "time_ns": null,
  "history": {"pos": [], "times": []}
}
~~~

The camera refers to the original image. The keypoints must be the zero-based HLoc coordinates in that image, to which the converter adds half a pixel for COLMAP. It reads the first 50 references of the query, or all of them if there are fewer. For the next query of the sequence, copy `history_after` and `times_after` of the previous result into `history`, the list of previous outputs, and set the new `time_ns`. Times are integer nanoseconds, or null throughout the sequence. Start each sequence with an empty list.

Subtract a constant offset from maps in UTM or similar coordinates so that positions stay below about 1e5 m. PnP and the projection lose accuracy far from the origin.

We tested the converter on the HLoc files of 140 queries. All counts and selected poses were those of the evaluation.

To keep the input small, the converter stores all camera centers but only the landmarks and tracks of the retrieved cameras and of the map cameras near the candidates. It solves the candidates once to find these cameras and does not store the solutions. Make the input again after any change to the solver or to `geometry.py`.

## Input arrays

All indices are zero-based.

* `xyz`, `cameras`: landmark positions and centers of all map cameras.
* `selected`, `offsets`, `tracks`: the cameras with stored tracks. The landmarks of camera `selected[i]` are `tracks[offsets[i]:offsets[i+1]]`.
* `refs`: the retrieved cameras in order. `cluster_ids` and `cluster_ends` list the covisibility clusters in the traversal order of HLoc, which affects RANSAC sampling. The runner checks them against the tracks.
* `key`, `xy`, `lm`: keypoint number, pixel and landmark of each distinct match. A keypoint may have several landmarks. Entry i of `supplier` is a retrieved camera and entry i of `pair` is a match that it supplies.
* `past`, `past_times`, `time_ns`: previous selected centers, their times and the time of the query. A missing time is -1. Entries of `past` that are not finite and pairs with equal times give no prediction.
* `model`, `width`, `height`, `params`: the COLMAP camera.

## Output

Poses are 3x4 camera-from-world matrices [R | t] with center -R^T t. `sources`, `centers`, `counts` and `details` follow the candidate order. `counts` holds k and n, and `matched_landmarks` is M. `details` adds k/n, k/M, the landmark overlap, the distance to the predictions and the two terms of the score. `selected_cam_from_world` is the selected candidate and `cam_from_world` the final pose after the refinement. `hloc_cam_from_world` is the HLoc output after the same refinement, for comparison.

With `--verify` the indices and counts must agree exactly, and centers and matrices within 1e-6. Other library versions can change the RANSAC results. `count_landmarks` rounds each matrix to nine decimals because the evaluation stored the poses in this form.
