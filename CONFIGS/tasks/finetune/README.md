# CSV fine-tuning entry

`train_finetune.sh` reads `CONFIGS/tasks/finetune/tasks.csv` and launches `torchrun -m app.main` directly.
The launcher is Bash; it does not call a Python wrapper or generate task YAMLs.
The 177 standard task entry YAMLs are retained under
`CONFIGS/archive/finetune-standard/`; the loader resolves their old paths for
existing commands. The 71 historical task data fragments are archived under
`CONFIGS/archive/finetune-data/`; the config loader maps individual old paths
for special experiments. BASELINES also reads `tasks.csv` for task discovery.
Sampling presets remain here.
The data preparation utilities read `tasks.csv` and no longer generate per-task
YAML files.

## Files and precedence

- `default.yaml`: shared defaults (`meta.save_latest=false`, patience 10).
- `defaults/{a,v,va}/{clip,instance}/default.yaml`: six modality/sampling entries.
  They reuse the existing model, sampling and optimization fragments, but do not
  reference task-specific YAMLs.
- `tasks.csv`: 71 unique tasks (38 mental + 33 nonmental). Audio supports all 71;
  video/VA support the 53 tasks whose CSVs contain both modalities.

Precedence: model/sampling/optimization fragments → shared defaults → entry YAML
→ CSV fields and overrides → selected CHECKPOINT → trailing KEY=VALUE arguments.

All nonmental tasks use `clip`, with one sentence or clip per example. Mental
tasks use `instance` and group eight sentences. Defaults follow the shared
configurations for seed, batch size, epochs,
sampling, model and VA regression selection by MAE. Audio defaults to batch 16,
video to 64, VA to 4, all **per GPU**. VA defaults to 20 epochs; audio to 100 and
video to 80. These are not imports of the tuned `mental-auto/*-best.yaml` variants.

Ordinary audio and video regression default to `model.regression_head=layer_weighted`.
Audio uses all global Transformer blocks and video uses `model.out_layers`.
To reproduce the attention head, pass `model.regression_head=attentive` and
use a distinct `RUN_NAME` if the existing output is already complete.
The layered head averages tokens and clips per layer, learns one softmax weight
per layer, and predicts with a small MLP.

VA fine-tuning filters unreadable audio and pairs whose audio/video durations
differ by more than `max(0.5 seconds, two video frames)` in both training and
validation. It uses the same filter as BASELINES; `logs/filtered_pairs.csv`
records excluded pairs, and `train.log` records the counts for each split.
The remaining pairs still undergo the VA synchronization preflight.

CHECKPOINT is required for standard runs: `meta.read_checkpoint` for a/v,
`finetune.pretrained_checkpoint` for va. Mental-auto routes include a default
checkpoint; CHECKPOINT overrides it. RUN_NAME distinguishes experiments in the
output path; use different names for different pretrained weights.

## CSV fields

| Field | Meaning |
|---|---|
| enabled | 1 runs the row; 0 disables it |
| task_id | Unique task name, also used by TASKS filters |
| dataset | Dataset identifier from the task registry |
| scope | mental or nonmental |
| task_type | classification, regression, multi_label_classification |
| num_class | Number of classes/labels; regression uses 1 |
| csv_path | Dataset CSV, resolved from the repository root |
| label_column | Exact label column, including underscores |
| modalities | Supported modes separated by `\|`: a or a\|v\|va |
| profile | clip or instance |
| output_dir | Output template; supports {modality}, {catalog}, {task_id}, {run}. {catalog} is ordinary for nonmental and mental for mental. |
| best_metric / best_metric_mode | VA checkpoint/early-stop metric and min/max |
| overrides | Optional `KEY=VALUE;KEY=VALUE` for task-specific differences |

Example overrides: `data.batch_size=8;optimization.lr=0.0002`.
Values use the existing `app.main --set` syntax. CSV fields containing commas
must be quoted, with internal double quotes doubled; spreadsheet CSV exports
work. Keep each CSV record on one physical line. A semicolon separates override
entries and cannot appear inside an override value. No shell expansion/eval is
performed on CSV content.

Dataset media roots still come from `CONFIGS/datasets.csv`; add a new dataset
there as well as adding its task row here. Split `-1` exclusions in dataset CSVs
are respected by the existing loaders.

## Commands

Run from the repository root, or use an absolute path to the shell script.

Preview the 33 nonmental audio jobs without training:

```bash
CUDA_VISIBLE_DEVICES=0 SCOPE=nonmental DRY_RUN=1 \
CHECKPOINT=/home/data/sdd/mental/OUTPUTS/pretrain_a/emotion2vec-plus-large/FaVoR-2to6s/latest.pt \
RUN_NAME=favor-2to6s bash train_finetune.sh a
```

Run those jobs by removing `DRY_RUN=1`:

```bash
CUDA_VISIBLE_DEVICES=0 SCOPE=nonmental \
CHECKPOINT=/home/data/sdd/mental/OUTPUTS/pretrain_a/emotion2vec-plus-large/FaVoR-2to6s/latest.pt \
RUN_NAME=favor-2to6s bash train_finetune.sh a

CUDA_VISIBLE_DEVICES=1 SCOPE=nonmental \
CHECKPOINT=/home/data/sdc/FAVOR/CKPT/emotion2vec_plus_large/model.pt \
RUN_NAME=emotion2vec-official bash train_finetune.sh a
```

Use different terminals for parallel queues. GPU count follows the visible GPU
IDs (`--nproc_per_node=gpu`). Global batch = per-GPU batch × GPU count (without
gradient accumulation).

Run one video task with an explicit per-GPU batch override:

```bash
CUDA_VISIBLE_DEVICES=0,1 TASKS=MER242526-pos-intensity \
CHECKPOINT=/home/data/sdc/FAVOR/CKPT/vjepa2/vitl.pt RUN_NAME=vjepa2-official \
bash train_finetune.sh v data.batch_size=16
```

Preview mental VA with a different epoch budget and shared preflight cache:

```bash
CUDA_VISIBLE_DEVICES=0,1 SCOPE=mental DRY_RUN=1 \
CHECKPOINT=/home/data/sdd/mental/OUTPUTS/pretrain_va_lejepa/JEPA-e5-latest-C1/step-75000.pt \
RUN_NAME=jepa-75k bash train_finetune.sh va \
  optimization.epochs=100 \
  data.sync_preflight_file=OUTPUT/finetune_va/mental/va_sync_preflight.json
```

Use the tuned mental-auto route for all 38 mental tasks, or add TASKS to select
individual tasks. The three routes are `anxiety-best`, `depression-best` and
`total-best`; the default scope is mental and the modality must be va:

```bash
CUDA_VISIBLE_DEVICES=0,1 MENTAL_AUTO=anxiety-best DRY_RUN=1 \
  bash train_finetune.sh va

CUDA_VISIBLE_DEVICES=0,1 MENTAL_AUTO=depression-best TASKS=DSM-Depression \
  bash train_finetune.sh va

# The same route can also fine-tune the 15 ordinary VA tasks.
CUDA_VISIBLE_DEVICES=0,1 VA_ROUTE=total-best SCOPE=nonmental \
  RUN_NAME=total-best-b1 DRY_RUN=1 bash train_finetune.sh va data.batch_size=1
```

The default output is `OUTPUT/finetune_va/mental/<task>/<route>/`.
An explicit RUN_NAME replaces `<route>`, and CHECKPOINT overrides the route's
initialization. The original 108 entries are archived under
`CONFIGS/archive/finetune-mental-auto/`; their old app.main paths still resolve.
These routes use the transferred 100-epoch, patience-10 settings, not the
original 5-epoch autoresearch runs. Existing unmarked outputs are backed up and
restarted by this launcher; they are not automatically resumed.
`VA_ROUTE` is the general alias of `MENTAL_AUTO`. Ordinary clip tasks use one
clip per example with the route's instance head, including AVEC2014-PHQ.
Ordinary output uses `OUTPUT/finetune_va/ordinary/<task>/<run>/`.

Filters: SCOPE=all/mental/nonmental, TYPE=regression (or another task type),
TASKS='DSM-*,IEMOCAP-*'. Filters intersect. TASK_CSV selects another catalog.
Trailing overrides take priority for every selected job. The launcher validates
the selected queue before starting. After a successful process exit, the launcher
marks an output complete only if `best.pt`, `logs/history.csv` and `logs/best.csv`
are nonempty. Subsequent runs skip marked, intact outputs. If the new default
directory does not exist, the launcher also checks for a completed run in the
previous `catalog` location or, for a mental VA route, `mental-transfer`. An
incomplete directory at the target path is moved to a sibling
`.incomplete-<timestamp>` directory before a fresh run. Failed jobs do not stop
the queue; the launcher returns a nonzero status
afterward if any job failed. A preview makes no filesystem changes and validates
command/config construction, not GPU memory, media integrity or checkpoint
compatibility.

## FaVoR-VA v2 的 14 项并行验证

`python -m utils.queue_va14` 用同一份权重运行 10 项公开任务和 4 项临床任务。双卡
预览比较所有可行分组，并尽量让两张卡同时收尾。运行时根据每张卡的剩余显存选择
batch 和 activation checkpointing，已有进程的卡也能接任务。队列会给自己已启动的
任务预留到预计训练峰值，留够余量后再在同一张卡启动其他任务。

```bash
# 预览本机 GPU 的排程，使用 nvidia-smi 的编号；省略 --gpus 时使用可见的卡。
python -m utils.queue_va14 --dry-run --gpus 0,1

# 估算任意卡数与显存。@ 后是相对 PRO 6000 的实测吞吐倍数。
python -m utils.queue_va14 --hardware 96@1,48@0.65,48@0.65

# 启动或续跑，使用相同的权重和独立输出目录。
python -u -m utils.queue_va14 --checkpoint /path/to/va-v2.pt \
  --run-dir OUTPUT/p1_eval/my-va14-run --gpus 0,1
```

预览分别给出沿用历史早停轮数和全部跑满 20 轮的墙钟耗时。每轮另计约 1 分钟保存
断点。实机用 `--speeds 1,0.65` 按 GPU 顺序传吞吐倍数，校准时在同一个任务上使用
相同的 batch 和 activation checkpointing 设置。未校准时速度统一按 PRO 6000 估算，
小显存配置的容量与重计算代价也属于估算。预览按每卡串行计算耗时，同卡并跑的实际吞吐
取决于计算和 I/O 竞争。

续跑时跳过带完成标记且产物齐全的任务，未完成项从最近保存的轮次接着跑。已有断点的任务
保留原 batch 和重计算设置，可以换到显存足够的卡继续。失败任务保留产物，当次继续跑
其他任务，后续可以重发原启动命令。每个任务输出独立的 `launch.log`、`best.pt` 和
`logs/best.csv`。完成后回收该任务用于续跑的 `latest.pt`。
