# History-Guided Pose Reselection (HPR)

Code for **Beyond Pose Selection: Expanding Candidates for Visual Localization without Odometry** by Jaehyun Kim, Wonseok Kang and Tae-wan Kim.

HPR adds candidate poses by solving for a pose on blocks of five retrieved images. It ranks the poses using landmark overlap and positions predicted from its previous outputs. The [example](example/README.md) starts from feature matches and an SfM map and returns a refined camera pose. The [selection rule](selection_rule/README.md) can also be used on its own.

## Run a synthetic query

Use Python 3.12 in a fresh environment. Run the commands from the directory containing this README.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -IB selection_rule/pose_selection.py
python3 -IB example/synthetic.py
python3 -IB example/run_demo.py example/synthetic.npz --verify example/synthetic_expected.json > decision.json
~~~

The example generates its own input, checks the candidates, selection and refinement, and writes the result to `decision.json`. It requires no benchmark images or model downloads. See [example/README.md](example/README.md) for instructions on using HLoc matches.

## Reproduce the accuracy results

The following scripts use NumPy to compute results and confidence intervals from the [per-sequence counts](counts/README.md). The supplementary material includes the processing time summaries and script for Tables S21 and S22.

~~~sh
python3 -IB counts/main/tables.py
python3 -IB counts/temporal/tables.py
python3 -IB counts/frontend/tables.py
python3 -IB counts/windows/tables.py
python3 -IB counts/roma/tables.py
~~~

On 61,377 queries across 47 sequences, HLoc has 2,981 failures at 5 m and 10 degrees. HPR corrects 1,016 and causes 130 new failures, leaving 2,095 failures before pose refinement. The scripts do not rerun retrieval, feature matching or map construction.

## Optional benchmark replay

For 4Seasons and LaMAR, follow the [candidate file instructions](candidates/README.md) and run `python3 -IB selection_rule/replay.py`. The script checks the per-sequence counts against the recorded results. Expect net gains of 456 and 213 queries, respectively. The candidate files are distributed separately in the supplementary material.

Original datasets are available from their providers under their respective terms. No benchmark images, maps, feature matches or per-query benchmark files are included here. The fitted parameters are in `selection_rule/model.json`. To fit parameters on your own labeled candidates, see the [fitting instructions](selection_rule/README.md#parameters-for-your-own-data).

## Licences

The original code and aggregate results are released under the [MIT licence](LICENSE). The clustering function in [example/from_hloc.py](example/from_hloc.py) adapts code from [Hierarchical-Localization](https://github.com/cvg/Hierarchical-Localization) under the [Apache License 2.0](LICENSE-APACHE-2.0). The benchmark providers retain their own terms.
