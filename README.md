# Matching Market Repair

Match projects to data providers under capacity constraints, update the allocation when a provider changes its data, and verify when the market has enough evidence to publish the new orders. The controller processes delayed trial results in launch order. The evaluator checks the published orders independently with deferred acceptance.

This repository contains source code and tests. You download the datasets from their providers and generate the features, scores, timings and replay files locally. No external result archive or private service is required.

| Goal | Start here | Requirements |
|---|---|---|
| Run a small two-period example | [Quick start](#quick-start) | Python and CPU |
| Build the DROID score and timing pools | [Prepare DROID](#prepare-droid) | Network access, FFmpeg, CUDA for feature extraction |
| Simulate one lab update or compare policies | [Single-provider updates](#single-provider-updates) | CPU, selected cohort and corresponding pool |
| Fit new models at each launch | [Fresh fits](#fresh-fits) | CPU, prepared features and a wrist checkpoint |
| Compare retention, monitoring and repeated updates | [Replay options](#replay-options) | CPU, cohort and pools |
| Compare two history policies on fresh data | [Paired retention and budget diagnostics](#paired-retention-and-budget-diagnostics) | CPU, prepared features and three initial checkpoints |
| Evaluate transfer across tasks | [DROID transfer checks](#droid-transfer-checks) | Held-out feature inputs |
| Run paired renewal and repair on larger markets | [Connected markets](#connected-markets) | CPU, C++17 and the wrist pool |

## Quick start

Use Bash on Linux with Python 3.12. The reference environment uses Python 3.12.7. Run commands from the repository root. Keep Python assertions enabled. Each new shell needs both activation commands.

```bash
git clone https://github.com/ustc-sunny/matching-market-repair.git
cd matching-market-repair
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
source env.sh

python -m unittest discover -s tests -v
python -B tests/test_paired_refit.py
python -m renewal --seed 30000 --output store/renewal-test
head -n 3 store/renewal-test/paths.csv
```

The example uses generated Bernoulli trials. It reuses observations across two decisions at fixed quality. One seed covers five gaps, three risk levels and two markets. The CSV separates the first and second decisions. Omit `--seed` and choose a fresh output directory for all 100 seeds. Run `python -m renewal` alone to compare block sampling with individual draws.

`env.sh` sets module paths, limits numerical libraries to one thread per worker and creates local directories under `store/`. In particular, `$RDIR` is `store/robot` and `$CAMERA_DIR` is `store/camera`. Keep these folders and `reports/` outside version control. Most runners refuse to overwrite an existing output directory.

## Prepare DROID

### 1. Download annotations and weights

The [DROID project](https://droid-dataset.github.io/) provides the robot recordings. We use the public Google Cloud Storage prefix `gs://gresearch/robotics/droid_raw/1.0.1/`. The [language labels and retained frame ranges](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837) and the [ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) come from separate sources. Check the terms of each source before use.

Install Git, curl, GNU coreutils and FFmpeg with ffprobe. Install a CUDA build of PyTorch for the frozen encoder. For example, the following commands use CUDA 12.4 wheels.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.cuda.is_available()'
command -v ffmpeg ffprobe curl sha256sum
bash prep/download_inputs.sh
```

The script downloads two JSON files into `store/raw/` and the weights into `store/robot/weights/`. It verifies all three SHA-256 digests. Use `bash prep/download_inputs.sh annotations` or `bash prep/download_inputs.sh weights` for a single stage. Retry interrupted downloads with the same command. A checksum mismatch stops the script. Set the affected file aside before requesting a fresh copy.

### 2. Select episodes before downloading videos

```bash
python -m list_raw
python -m fetch_details
python -m screen
python -m joint_split
```

1. `list_raw` paginates through successful episode metadata in the public bucket. An empty page may still have a continuation token. Wait for `store/raw/objects/done.txt`.
2. `fetch_details` checks episode IDs, paths, task annotations and frame ranges. It downloads the matching metadata into `store/raw/details/` and checks object sizes and digests.
3. `screen` checks metadata and agreement between at least two language instructions. The retained ranges must intersect the original stride-five grid. See `store/derived/droid_episodes.csv` and `reports/droid/`.
4. `joint_split` assigns each buyer site a single role across tasks. It writes `store/derived/metadata_manifest.csv` and checks its digest. The four tasks are folding, moving objects, pressing buttons and wiping.

### 3. Download and validate the selected media

Allow space for videos, HDF5 files and extracted features. This is the largest download. It fetches the selected recordings and any required replacements.

```bash
python -m validate_media
cat reports/droid/media_status.csv
```

For each selected episode, the downloader stores `traj.h5`, `ext1.mp4` and `wrist.mp4` under `store/raw/media/<id>/`. It checks timestamps, action shapes, decoded frame counts, hashes and the frame grid. Keep the resulting checks and audit thumbnails. See `store/derived/media_status.csv` for individual failures.

If a transfer fails, retry the failed stage before choosing reserves. The reference split expects exactly 13 unusable provider episodes. A different failure set, upstream change or solver version can change the cohort. Investigate the first failed check and preserve the logs. Do not change the expected counts or hashes to force a match.

```bash
python -m media_reserves
python -m droid_check
```

Reserves come from the same provider and task. The final cohort contains 23 eligible task–provider pairs with 45 trajectories each. Each of the four buyer tasks has 25 reference, 20 validation and 20 held-out trajectories. The checks verify all 1,295 IDs and the site split. Keep `store/derived/reserve_audit/candidate.csv` and `$RDIR/plan/droid_ranges.json`.

### 4. Encode and measure the two workloads

```bash
python -m droid_encode
python -m droid_fit
python -m wrist
wc -l "$RDIR"/raw/droid/*.jsonl "$CAMERA_DIR/pools/wrist.jsonl"
```

The frozen encoder processes the 1,215 non-held-out trajectories. It samples every fifth frame, normalizes the external and wrist embeddings separately, then concatenates them. Each trial draws 20 distinct provider trajectories from 45. Ridge regression with penalty 0.001 predicts Cartesian velocity and gripper position. It fits a reference model and an augmented model, then measures both on the same validation trajectories. A trajectory receives equal weight regardless of length.

The gain is `(L0 - L) / (L0 + L + 1e-8)`, where `L0` and `L` are the reference and augmented validation losses. The recorded duration includes both fits and both validation passes. The default simulated delay is `(duration_ns - 1) // 1000000`. Keep each score paired with its measured duration. Timings on new hardware can change the order of returns and subsequent decisions.

| Workload | Change to the provider data | Generated files |
|---|---|---|
| Frame | Restrict frames to the retained ranges. An equal-size random mask is a separate control. | `$RDIR/raw/droid/*.jsonl`, 23 files, each with 30 batches for each of raw, clean and random |
| Camera, named `wrist` in the CLI | Mask the provider's wrist features and keep both buyer views. Use the same batch IDs for both versions. | `$CAMERA_DIR/pools/wrist.jsonl`, 23 pairs × 2 versions × 30 batches |

For replay on another CPU machine, copy the verified cohort CSV and the required pool to the same relative paths. The count and random priority profiles also require the complete metadata CSV and both pools for `priority_audit`. Fresh fitting needs the features, batch plans and manifests from the original working tree. Preserve the code version and input hashes when reusing intermediates.

## Single-provider updates

After preparation, run the common priority profile for seed 3 on both workloads.

```bash
python -m run_market frame --seeds 3
python -m run_market wrist --seeds 3
cat store/runs/frame/common/3/shared/summary.csv
```

The common ranking compares Batch, Overlap and Priority-TopK at initialization. Each of the twelve single-lab updates starts independently from the same drained Batch checkpoint. Under lab-specific priorities, the controller compares Batch, Overlap, All and Reset. Reset clears the trial history and keeps the reference orders and stream positions. Only the evaluator uses the empirical pool means to compute target orders.

To complete the grid, keep the seed 3 runs above and add the remaining seeds and profiles. `priority_audit` writes the capacity and ranking checks and `store/priority_audit/design.json`.

```bash
python -m priority_audit
for task in frame wrist; do
  python -m run_market "$task" --seeds 4 5 6 7 8 9
  for profile in count random1 random2 random3; do
    python -m run_market "$task" --profile "$profile" --seeds 3 4 5
  done
done
```

Use `--mode own` to charge each selector its own initialization and one repair, `--mode monitor` to compare monitored and unmonitored Batch, or `--mode budget` for matched launch ceilings. Use `--shadow` to check incremental monitoring against full recomputation.

In `store/runs/<task>/<profile>/<seed>/<mode>/`, inspect `settings.json`, `paths.csv`, `summary.csv` and the individual JSON records and NumPy traces. Budget runs also produce `budgets.csv`. The default summary averages the updates within a seed. Average the seed means with equal weights.

- `trials` includes all launches, including those pending at publication. `cpu_s` measures controller CPU time in seconds.
- `pub` records the first publication. `ready` additionally requires all issued reports to return and be processed in launch order for each offer. A capped, incomplete phase may remain uncommitted by the planner. Missing times stay empty. Capped columns charge 300,000 rounds for missing correct events.
- Check `status`, `correct` and `done` separately. Keep incomplete runs and errors distinct from runs that reached the configured limit.

## Fresh fits

Keep the prepared feature archive and the matching shared wrist checkpoint. For example, the command below reads `store/runs/wrist/common/3/shared/initial_batch_RLR-P.json` created by the single-seed example.

```bash
python -m refit --profile common --seed 3 --labs b --workers 1 --diagnostic
cat store/refit/common/3/subset_b/paths.csv
```

Each launch fits and validates two ridge models on the CPU. An updated offer draws a fresh set of 20 provider trajectories. An unchanged offer draws with replacement from the 30 preselected batches. The controller stops launching at publication or 1,024 trials and drains pending feedback. The optional diagnostic uses a separate stream of 64 batches per changed offer. It shares those batches across profiles and seeds and never passes the answers to the controller.

After preparing the complete shared grid, run all twelve labs for each priority and seed.

```bash
for profile in common count; do
  for seed in 3 4 5; do
    python -m refit --profile "$profile" --seed "$seed" --workers 1 --diagnostic
  done
done
```

## Replay options

These commands initialize a drained Batch checkpoint from the local pools. Use a new `--output` directory for each run. The count profile requires `python -m priority_audit`.

```bash
python -m replay_grid frame --seed 3 --notice a --retain plus1 --output store/retained
python -m replay_grid wrist --seed 3 --notice b --monitor full --output store/full
python -m replay_grid frame --seed 3 --notice a --timing --output store/paired-cpu
python -m replay_grid frame --permutation 0 --screen overlap --output store/chain0
python -m replay_grid wrist --profile count --renewal --output store/renew
```

| Option | Effect |
|---|---|
| `--retain` | Choose `valid`, `orders`, `reset`, `plus1`, `plus2` or `plus4` before learning which lab changes. A plus rule keeps orders and up to the specified number of declined offers per buyer. |
| `--screen` | Use `batch` for a proposal boundary, `overlap` for overlapping alternatives or `within` to include comparisons within a batch. |
| `--monitor` | Use `inc` to check changed predicates, `full` to recompute the certificate at each prefix or `off` to disable monitoring. |
| `--delay` | Multiply the measured duration by `0`, `0.25`, `0.5`, `1`, `2` or `5` before rounding for the update. |
| `--timing` | With common priorities and the default Batch setup, alternate full and incremental checks. Verify identical trajectories and take the median of three measurements after warm-up. |
| `--permutation 0` through `9` | Carry orders and evidence forward over twelve changes, one per provider. Without this option each update starts at the initial checkpoint. |

Read `paths.csv` for charges and clocks. With `--timing`, each `timing_*.json` records both timing series. With `--permutation`, the last completed row contains cumulative charges. If a repair cannot finish, later notices remain blocked.

## Connected markets

The CPU runner takes the measured wrist pool and generates connected graphs with twice as many providers as buyers, independent provider priorities and five or ten offers per buyer. Each buyer and provider can hold two orders. Build the pool first, or point `--pool` to a copy. The runner builds its own C++17 binary using `g++` or `CXX`.

```bash
python market_replay/run.py --buyers 50 --degree 5 --replica 1 --notice one --entry-only --out store/entry
python market_replay/run.py --buyers 10 --degree 5 --replica 1 --cap 327680 --only repair --out store/demo
cat store/demo/summary.csv
```

The entry check evaluates the original orders, renewal with the previous orders as reference, and repair after resetting the changed column. It issues no new trials. The starting allocation comes from deferred acceptance at the original pool means. A finite sample history may be insufficient to certify that allocation.

To compare no-change renewal with a single-provider update on the same graphs, run both methods and both branches together. Start with one worker on a memory-constrained machine.

```bash
for n in 50 100; do
  python market_replay/run.py --buyers "$n" --degree 5 --history 4096 \
    --notice one --replica {1..10} --jobs 4 --out "store/paired-$n"
done
```

Use `--only repair` or `--only renewal` to run one branch. `--notice pct10` changes 10% of providers. The default market-wide launch budget is 65,536 times the buyer count. `--cap` sets an absolute number of new launches. `--history exact` supplies exact means on unchanged offers. `--midpoint` adds an optional allocation check. Use `python market_replay/run.py --help` for supported sizes and history levels.

- `entry.csv` gives the graph seed, checks and target changes. `summary.csv` records each method and branch. The shared unchanged set excludes the same provider columns from both branches. `issued_shared_U` counts launches on that set and `touched_shared_U` counts distinct offers sampled there.
- A launch cap allows outstanding reports to drain. An unpublished run still incurs every launch. Two runs that exhaust the cap can have equal charges and different unresolved comparisons.
- Inspect the per-run `stages.jsonl`, `observe.txt` and `ledger.json.gz` for requested work, candidate sets, first launches and final intervals. For unpublished runs, `diagnostic.json.gz` records a bounded search for two possible allocations and tests compatibility with historical orders when a witness is found. Failure to find a witness leaves the question open.

## DROID transfer checks

After fixing the validation choices, keep the original download history and run the following stages. These commands need the corresponding media and feature archive. The sealed and moving stages use the GPU.

```bash
python -m transfer_scores sealed
python -m panel_rows
python -m transfer_scores prepare-moving
python -m transfer_scores moving
python -m transfer_scores compare
```

The sealed stage evaluates held-out trajectories. Run `panel_rows` on the resulting scores. In `store/evaluation/rows/panel_summary.csv`, V uses validation scores, T uses test scores, P replaces only the moving row and Q replaces every row except moving. The reference orders stay fixed.

The prepare-moving and moving stages replace the moving task's validation panel using new scenes at the same site and a separate set from new sites. The comparison holds the original orders fixed as the reference. Inspect `store/evaluation/allocations.csv`.

## Optional robomimic inputs

Use the same environment and weights. Allow about 69 GB for the three source HDF5 files plus space for extracted features. The fetcher also accepts existing `store/raw/robomimic/<task>.hdf5` files. It checks file layout and writes the local manifests.

```bash
python -m robomimic_fetch
python -m prepare lift_real can_real tool_hang_real
python -m fit lift_real can_real tool_hang_real
```

The Tool Hang external view is `image_side`. The other two tasks use `image`. All three use `image_wrist`. Scores and measured delays go to `$RDIR/raw/<task>.jsonl`.

## Simultaneous updates and evidence retention

After preparing both DROID pools, load the environment and run the joint replay.

```bash
python controls/joint.py droid --workers 4
```

For each seed from 3 to 9, a shuffled cycle of twelve labs yields twelve overlapping windows each of sizes 1, 3, 6 and 9, plus one update to all twelve labs. Every window starts independently from a newly built, drained Batch checkpoint for that seed and workload. Batch, Overlap and All keep valid trials. Reset uses Batch with no evidence, preserving orders and continuing the streams of unchanged pairs. A full DROID reset reuses the identical Batch branch (`alias=1`). Single-lab frame updates also include `booked`, which retains valid evidence for previously executed orders only.

After preparing all three robomimic pools, the following commands fit the additional views and run all seven nonempty combinations of X, Y and Z. X and Z lose the wrist view. Y regains the external view.

```bash
python controls/fitcross.py --workers 3
python controls/joint.py robo --workers 4
```

The additional pools are in `store/controls/versions`. Both replay commands write `paths.csv`, `units.csv`, `summary.csv` and `paired.csv` under `store/controls/droid` or `store/controls/robo`. DROID averages windows within seeds. Robomimic averages the three seeds within each split before weighting the ten splits equally. Its `notices.csv` separates the seven combinations. Trial counts include launches pending at publication. Missing correct publication or completion receives the 300,000-round cap in the aggregate, with uncapped event fields in the path file. A failed initialization stops the run because subsequent comparisons require a common drained checkpoint.

## Optional held-out transfer check

Finish both joint replays before this check. Retain each task's raw robomimic HDF5 file, all DROID features and the media and integrity records for the 80 held-out DROID episodes. Run the following stages from the same working tree.

```bash
python controls/heldout.py freeze
python controls/heldout.py score
python controls/transfer.py
```

The first command computes orders on validation pools, cross-checks the single-lab branches of the joint replays and freezes the code, input hashes and orders under `store/controls/heldout/plan`. It reads no held-out images or scores. Run `score` only once the validation choices are final. It verifies the freeze before encoding held-out observations with CUDA and FFmpeg. It compares the same fitted models on validation and held-out panels. A retry uses the frozen configuration and cached task results. A completed run rechecks its outputs without rescoring.

The last command reads the checked scores and computes which orders survive reallocation. See `store/controls/heldout/reports/{orders,summary,edits,edits_summary}.csv`. The transfer comparison covers DROID frame restrictions, matched random frames and wrist removal, and the X change on robomimic. It holds the original validation orders fixed as the renewal reference.

## Additional scale sweeps and consecutive updates

Use Linux with a C++17 compiler (`g++` by default, or set `CXX`), SciPy and the Python dependencies above. The scale, delay, finite-history and degree sweeps use `store/camera/pools/wrist.jsonl`. It must contain 23 eligible pairs, two versions each and 30 batches per version. Simulated markets sample these measured score-duration pairs. Remeasuring durations can change both publication times and launch counts.

From the project root, execute in order. The last argument sets the process count (1–8). Start with one worker because large finite histories may require several GB of RAM per worker, plus disk space for traces.

```bash
source env.sh
bash scale/run.sh build
bash scale/run.sh test 1
bash scale/run.sh scale 1
bash scale/run.sh delay 1
bash scale/run.sh finite 1
bash scale/run.sh degree 1
```

- `scale` runs connected graphs with 10–500 buyers and exact means for unaffected pairs. Check `$SCALE_DIR/reports/scale.csv`.
- `delay` reuses those graphs, changes delay multipliers and compares monitored and unmonitored execution. It also builds the 4,096-observation histories. Check `$DELAY_DIR/reports/delay_summary.csv`.
- `finite` verifies the base traces, then checks per-pair caps of 65,536, 262,144 and 524,288 including the prior draws. Look in `$HISTORY_DIR/finite/reports/{cells,summary,pairs,finalboxes}.csv`. Only new trials are charged. Unresolved attempts stay in aggregate costs. Terminal-box diagnostics never change recorded publication times.
- `degree` uses nested graphs with 5–100 offers per buyer. See `$SWEEP_DIR/degree/reports/paired_summary.csv`.

For twelve successive updates, also prepare the DROID frame pool in `$RDIR/raw/droid/` and the eligibility manifest `store/derived/reserve_audit/candidate.csv`. Run `bash scale/run.sh chains 1`. The command generates independent initial checkpoints before replaying the notice sequences. Compare shared and per-method starts separately in `$DELAY_DIR/reports/chain_pairs.csv`.

Keep assertions enabled. Reuse a working directory only with the same inputs, compiler output and code. Use a fresh checkout for changed inputs or a new timing run.

## Air-quality control

Run these commands after setup. They use the UCI Beijing Multi-Site Air Quality archive. The first stage checks the archive hash and station coverage. The offline evaluator computes the reference means separately from online fitting.

```bash
curl -fL --retry 3 https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip -o store/raw/beijing.zip
python -m air_audit
python -m air_signal
python -m air_run
python -m air_check
```

Inspect `store/air_control/reports/air.csv`, `air_sources.csv` and `air_summary.csv`. The intermediate station and block files are in `reports/`.

## Paired retention and budget diagnostics

After preparing the Camera features, batches and Common initial checkpoints for seeds 3 through 5, use a fresh output directory. Run from the repository root on Linux.

```bash
source env.sh
python -B tests/test_paired_refit.py
python -B scripts/refit_retention.py --workers 4 --out store/paired_refit
```

The initial probe uses seed 3 and provider a, with a separate limit of 16 requests. Formal pairs start with identical drained ledgers, reset the changed column and keep either all valid observations or only booked offers. One process per pair controls both policies in alternating order. Every issued trial refits both predictors. Files under the output directory contain the state projections and one compressed trace per pair. Use the same destination to resume missing pairs.

Run `python -m retention_summary store/paired_refit` once all pairs have finished. The command checks both branches of every pair and writes `summary.csv`. The probe is excluded. Use a new directory when changing the inputs or settings. Worker counts must fit the available CPU set.

For a budget comparison, start a separate replay at each launch limit. This example uses one graph and the measured Camera pool. Pass `--replica {1..10}` in Bash to run the full set of replicas. Use a fresh output directory for each combination of size, notice, history and cap.

```bash
n=50
for divisor in 8 2 1; do
  cap=$((65536 * n / divisor))
  out="store/budget-$n-$cap"
  python market_replay/run.py --buyers "$n" --degree 10 --history 4096 \
    --notice pct10 --replica 1 --cap "$cap" --only repair --out "$out"
  python market_replay/decisions.py "$out"
done
```

Read `decisions.csv` alongside each run's `summary.csv`. The three output rules share the same charges and preserve any publication. If the controller abstained, the midpoint and empirical rules form alternative orders from the final monitor box and valid observations. The evaluator checks them against the pool means after the run. `max_gain` measures the largest adjusted improvement among blocking pairs. The `pass_*` flags test upper bounds at fixed tolerances. They never change publication status. Use finite histories for this comparison.

## License

The [MIT license](LICENSE) covers the code. Each dataset, annotation source and model checkpoint retains its own terms of use.
