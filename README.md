# GTG-memory

Can earlier frames help a model recognize a skipped step in a cooking video? GTG-memory extends [GTG2Vid](https://github.com/robert80203/GTG2Vid) with two visual memory states. One follows recent actions. The other changes slowly, preserving evidence from earlier in the video. A task graph constrains which steps can follow each other.

[Results](#results-on-egoper) · [Method](#how-it-works) · [Setup](#setup) · [Evaluation](#evaluate-a-saved-run) · [Training](#train-a-new-model) · [Citation](#citation)

> [!IMPORTANT]
> **The archived results are available immediately.** You can check the numbers with Python's standard library. Running the model requires processed data and the [pinned GTG2Vid loaders](#1-install-the-dataset-loaders). New training runs select checkpoints on validation videos. The original scores below are historical and have not been recomputed with the corrected evaluation code.

## Results on EgoPER

The [five-task report](https://github.com/ZibangNie/GTG-memory/blob/main/reports/compare_runs/20260403_023208/comparison_report.md) compares a retrained baseline with a visual-memory model initialized from a pretrained backbone. Each task contributes equally to the mean.

| Metric | Baseline | Visual memory | Change in points |
| :--- | ---: | ---: | ---: |
| Action segmentation F1 at 0.5 IoU | 68.7 | 69.5 | +0.8 |
| Error detection F1 at 0.5 IoU | 31.4 | 31.5 | +0.1 |
| Omission IoU | 47.1 | 49.3 | +2.2 |
| Omission recall (logged as `oAcc`) | 74.9 | 67.6 | −7.3 |
| Error recognition w-F1 at 0.5 IoU | 2.1 | 1.2 | −0.9 |

**The gains varied by task.** Omission IoU rose by 13.7 points on oatmeal and fell by 4.1 on coffee. Omission recall fell on all five tasks. The [omission scorer](utils/metrics.py) considers only videos with at least one annotated omission. It divides correctly predicted omissions by the union of predicted and annotated omissions for IoU, and by the number of annotated omissions for recall.

<details>
<summary><strong>Check the five-task averages without downloading data or loading weights</strong></summary>

From the repository root, run this in a Bash shell with Python 3. It reads the [archived CSV](https://github.com/ZibangNie/GTG-memory/blob/main/reports/compare_runs/20260403_023208/comparison_summary.csv) for the exact runs listed in the report.

```bash
python - <<'PY'
import csv
from statistics import mean

path = "reports/compare_runs/20260403_023208/comparison_summary.csv"
with open(path, encoding="utf-8", newline="") as source:
    rows = list(csv.DictReader(source))
tasks = {"tea", "oatmeal", "pinwheels", "quesadilla", "coffee"}
assert len(rows) == 5 and {row["task"] for row in rows} == tasks
for metric in ("tas_f1_050", "ed_f1_050", "omit_oiou", "omit_oacc", "er_wf1_050"):
    base, vm = [mean(float(row[f"{run}_{metric}"]) for row in rows)
                for run in ("baseline", "vm")]
    print(f"{metric:14} {base:5.1f} -> {vm:5.1f}  ({vm-base:+.1f})")
PY
```

This checks the arithmetic. Evaluating video predictions again requires the files described in [Setup](#setup). To rebuild the report from the archived logs instead, use the exact run manifest. The [comparison script](scripts/compare_egoper_runs.py) resolves the stored directory names relative to this checkout. A tag that matches several directories requires an explicit choice.

```bash
python scripts/compare_egoper_runs.py \
  --run_manifest reports/compare_runs/20260403_023208/comparison_summary.json
```

</details>

### Limits of the comparison

- The [previous training loop](https://github.com/ZibangNie/GTG-memory/blob/099e3b27f209370cf09e2a792a8b2e6008dcd6e7/runner.py#L1085-L1107) used the test loader for checkpoint selection and test labels to filter error types. Treat these runs as exploratory. A held-out comparison requires retraining and a separate test pass.
- The [old segment scorer](https://github.com/ZibangNie/GTG-memory/blob/099e3b27f209370cf09e2a792a8b2e6008dcd6e7/utils/metrics.py#L70-L126) could count wrong labels at threshold zero and shorten the final segment. The updated scorer requires positive overlap between matching classes, includes the last frame and records unavailable omission scores as `NA`.
- The baseline and memory model use different initializations. A controlled ablation would start both from the same backbone. [Semantic memory and soft-candidate error recognition](https://github.com/ZibangNie/GTG-memory/blob/main/docs/experiments_summary.md) remain exploratory.

## How it works

```mermaid
flowchart LR
    A["Video features"] --> B["GTG backbone"]
    B --> S["Short memory"]
    S --> L["Slow memory"]
    B --> L
    B --> F["Frame scores"]
    S --> F
    L --> F
    F --> D["GTG2Vid alignment"]
    G["Task graph"] --> D
    D --> R["Steps and omissions"]
    D --> E["Error recognition"]
```

The [visual scorer](https://github.com/ZibangNie/GTG-memory/blob/main/models/visual_memory.py) combines a GRU state, a slowly updated state and the current frame representation. [GTG2Vid](https://github.com/ZibangNie/GTG-memory/blob/main/dp/graph_utils.py) aligns the scores to the task graph. The [runner](runner.py) uses a second alignment that retains every step to help classify errors.

[Project recap](https://github.com/ZibangNie/GTG-memory/blob/main/docs/project_recap.md) · [Code guide](https://github.com/ZibangNie/GTG-memory/blob/main/docs/code_structure.md) · [Experiment notes](https://github.com/ZibangNie/GTG-memory/blob/main/docs/experiments_summary.md)

## Setup

Use a Linux shell from the repository root. These steps cover the visual-memory experiment on **EgoPER tea**.

### 1. Install the dataset loaders

Run the [setup script](scripts/setup_loaders.py) with Python 3. It downloads the two Python modules below at a fixed upstream commit and checks their SHA-256 digests before writing them. It leaves existing files intact. The second command verifies an existing installation offline. Keep these local dependencies under `datasets/` and processed videos under `data/`.

```bash
python scripts/setup_loaders.py
python scripts/setup_loaders.py --check
```

| Local path | Upstream source | Purpose |
| --- | --- | --- |
| `datasets/gtg_dataset_loader.py` | [GTG2Vid loader](https://github.com/robert80203/GTG2Vid/blob/49e3a98c8576c7faa41fe9f59cfd8971b8e95c8e/datasets/gtg_dataset_loader.py) | Reads video features and frame labels |
| `datasets/loader_graph.py` | [GTG2Vid graphs](https://github.com/robert80203/GTG2Vid/blob/49e3a98c8576c7faa41fe9f59cfd8971b8e95c8e/datasets/loader_graph.py) | Defines the task graphs |

### 2. Prepare the environment

[environment.yml](https://github.com/ZibangNie/GTG-memory/blob/main/environment.yml) records the original Linux environment with Python 3.8.16, PyTorch 1.13.1 and CUDA 11.7. Review the hardware-specific pins before creating it. The commands below remove the original machine's environment path from a temporary copy.

```bash
env_file=$(mktemp --suffix=.yml)
sed '/^prefix:/d' environment.yml > "$env_file"
conda env create -f "$env_file"
conda activate EL
python -c "from datasets.gtg_dataset_loader import VideoDataset, get_data_dict"
python -c "from datasets.loader_graph import GraphLoader"
python main.py --help
```

A successful import and the CLI help confirm that Python can load the entry point. They do not check the dataset or checkpoint.

### 3. Prepare processed data

The input is a sequence of precomputed features. See [EgoPER](https://github.com/robert80203/EgoPER_official) and [CaptainCook4D](https://captaincook4d.github.io/captain-cook/) for the original datasets. Follow the [GTG2Vid data request instructions](https://github.com/robert80203/GTG2Vid#download-datasets) for features, annotations, splits and pretrained weights.

Set `root_data_dir` in the [tea visual-memory config](https://github.com/ZibangNie/GTG-memory/blob/main/configs/EgoPER/tea/generated/vc_4omini_post_db0.6.visual_memory.train.json) to the directory containing the four JSON files below, for example `data/EgoPER`. The [split reader](utils/evaluation.py) opens only the training and validation lists for training, and only the test list for a standalone evaluation. Use disjoint video IDs in all three files.

```text
data/EgoPER/
├── action2idx.json
├── idx2action.json
├── actiontype2idx.json
├── idx2actiontype.json
└── tea/
    ├── training.txt
    ├── validation.txt
    ├── test.txt
    ├── vc_v_features_10fps/
    ├── refined_label_v3/
    ├── vc_chatgpt4omini_error_features/
    ├── vc_normal_action_features/
    ├── chatgpt4omini_error.txt
    └── normal_actions.txt
```

The [mapping filename](runner.py) is singular, `idx2actiontype.json`. Each entry in the tea split files needs a corresponding feature array and frame-label file with matching lengths.

<details>
<summary>Other tasks and baseline scripts</summary>

EgoPER also includes oatmeal, pinwheels, quesadilla and coffee. CaptainCook4D uses breakfastburritos, cucumberraita, microwaveeggsandwich, ramen and spicedhotchocolate. Its [breakfastburritos config](https://github.com/ZibangNie/GTG-memory/blob/main/configs/CaptainCook4D/breakfastburritos/vc_4omini_post_db0.0_ndb0_win100.json) reads `labels_10fps/`, lists `training.txt` for both training and validation, and reads `test.txt` for testing. For these legacy CaptainCook4D configs the runner reserves every fifth video, starting with the first sorted video ID, from the training list for validation. This is a video-level split. Provide separate lists to enforce a participant-level holdout. The loader expects the `_360p` suffix on feature filenames.

Update each task's `root_data_dir` before running a batch. The scripts select GPU 0. The evaluation scripts read `best/` under each task. New training runs go into timestamped directories, so evaluate those runs by name with `--load_dir`.

| Dataset | Train baseline | Evaluate existing checkpoints |
| --- | --- | --- |
| EgoPER | `bash train_EgoPER.sh` | `bash eval_EgoPER.sh` |
| CaptainCook4D | `bash train_CaptainCook4D.sh` | `bash eval_CaptainCook4D.sh` |

</details>

## Evaluate a saved run

Use only checkpoints of known provenance. The following command reads the tea run named in the archived report. The separate output directory keeps the original logs intact.

```bash
config=configs/EgoPER/tea/generated/vc_4omini_post_db0.6.visual_memory.train.json
run=vm_warmstart_04_02_07_33_44
test -s "ckpts/EgoPER/tea/$run/best_checkpoint.pth" && \
python main.py --config "$config" --eval --load_dir "$run" --save_dir tea_vm_eval
```

Inspect `ckpts/EgoPER/tea/tea_vm_eval/log/` for `action_segmentation.txt`, `error_detection.txt` and `error_recognition.txt`. The archived tea logs report segmentation F1@0.5 of **71.8** and omission IoU of **40.9**. New results may differ after the scoring fixes. The checkpoint loader maps tensors to the current device. Pick a new `--save_dir` each time or omit it for a unique `eval_<timestamp>` directory.

## Train a new model

The tea configuration initializes the backbone from `ckpts/EgoPER/tea/best/best_checkpoint.pth`. It runs 10 epochs of 100 iterations each. Use the following for an exploratory training run after completing setup.

```bash
config=configs/EgoPER/tea/generated/vc_4omini_post_db0.6.visual_memory.train.json
test -s ckpts/EgoPER/tea/best/best_checkpoint.pth && \
python main.py --config "$config" --dir vm_warmstart
```

The [training loop](runner.py) saves `best_checkpoint.pth` under `ckpts/EgoPER/tea/vm_warmstart_<timestamp>/`. To evaluate it, replace `run` in the evaluation example with that full directory name and give `--save_dir` a new name. Each epoch has a separate `validation/epoch_0001/log/` directory. The checkpoint records its epoch and validation score. Each run records the config and split IDs in `run.json`. The error vocabulary comes from `actiontype2idx.json` and excludes class zero, Normal and, for CaptainCook4D, Other.

### Compare a batch of EgoPER runs

Use [the full pipeline](scripts/run_all_egoper_pipeline.sh) for all five tasks or [the available-only pipeline](scripts/run_available_egoper_pipeline.sh) to prepare subsets first. Both scripts generate split or config files, run training and evaluation, and write a comparison under `reports/compare_runs/`. Review the dataset and warm-start paths before running them. Activate your environment first. On the original server, the scripts source `env.sh` when its Miniconda installation is present.

Each batch evaluates its own checkpoints, writes separate evaluation directories and passes their exact names to the report generator. New subset runs have an `available_` prefix. For a standalone evaluation, `bash scripts/eval_latest_all_egoper.sh baseline_retrain` uses the full config with the newest nonempty checkpoint matching `baseline_retrain_*` for each task. Older names may mix split conventions. To reproduce a specific run and split, use the explicit config and `--load_dir` example above.

## Offline tests

From the repository root, run the following with NumPy installed. The tests cover segment boundaries, split selection, output isolation, loader integrity and report inputs. They do not download data or load models.

```bash
python -m unittest discover -s tests -p 'test_evaluation.py' -v
```

## Citation

This research prototype builds on Shih-Po Lee and Ehsan Elhamifar's [Error Recognition in Procedural Videos using Generalized Task Graph](https://openaccess.thecvf.com/content/ICCV2025/papers/Lee_Error_Recognition_in_Procedural_Videos_using_Generalized_Task_Graph_ICCV_2025_paper.pdf) and their [GTG2Vid implementation](https://github.com/robert80203/GTG2Vid). Please cite the original work when using the method or implementation.

```bibtex
@InProceedings{Lee_2025_ICCV,
    author    = {Lee, Shih-Po and Elhamifar, Ehsan},
    title     = {Error Recognition in Procedural Videos using Generalized Task Graph},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {10009-10021}
}
```
