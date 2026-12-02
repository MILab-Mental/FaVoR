"""Plan and resume the FaVoR-VA v2 14-task fine-tuning queue."""

import argparse
import csv
import fcntl
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, replace


ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = Path("CONFIGS/tasks/finetune/defaults/va")
CATALOG = Path("CONFIGS/tasks/finetune/tasks.csv")
REFERENCE_BATCH = {"clip": 24, "instance": 3}

# P1-Core on PRO 6000: minutes through epoch 2, minutes per later epoch,
# and observed stop epoch (EmotionTalk estimated at its early-stop threshold).
# Subtract the save allowance from the two already-resumed tasks' steady timings.
SAVE_MINUTES = 1.0
TIMINGS = {
    "RAVDESS-emotion": (3.1, 2.84, 20),
    "MER2023-emotion": (6.1, 4.90, 11),
    "MER242526-26openset": (29.9, 28.67, 13),
    "CREMA-D-intensity": (2.4, 1.54, 20),
    "IEMOCAP-valence": (11.1, 10.14, 14),
    "AVEC2014-PHQ": (3.1, 2.00, 10),
    "DSMxSCL-AngerHostility": (27.7, 16.25, 17),
    "CREMA-D-emotion": (8.5, 7.57, 12),
    "IEMOCAP-emotion": (7.5, 7.98, 16),
    "MER242526-emotion": (12.1, 11.35, 14),
    "EmotionTalk-emotion": (25.2, 21.15 - SAVE_MINUTES, 15),
    "RESULT-total": (18.6, 16.78, 20),
    "RESULT-Depression": (17.8, 16.10, 11),
    "RESULT-Anxiety": (20.1, 18.61 - SAVE_MINUTES, 10),
}


@dataclass(frozen=True)
class GPU:
    id: str
    uuid: str
    name: str
    total: float
    free: float
    speed: float = 1.0


@dataclass(frozen=True)
class TrainingJob:
    gpu: GPU
    process: subprocess.Popen
    peak_gib: float


def smi(kind, fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"], text=True
    )
    return [[field.strip() for field in row] for row in csv.reader(output.splitlines()) if row]


def detected_gpus():
    return [GPU(index, uuid, name, float(total) / 1024, float(free) / 1024)
            for index, uuid, name, total, free, capability
            in smi("gpu", "index,uuid,name,memory.total,memory.free,compute_cap")
            if float(capability) >= 8]


def positive(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected a positive number, got {raw}")
    return value


def select_gpus(args):
    if args.hardware:
        return [GPU(str(i), "", "假设 GPU", positive(memory), positive(memory), positive(speed))
                for i, spec in enumerate(args.hardware.split(","))
                for memory, speed in [spec.split("@", 1)]]
    visible = args.gpus if args.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    cards = detected_gpus()
    if visible is not None:
        by_id = {value: gpu for gpu in cards for value in (gpu.id, gpu.uuid)}
        ids = [part.strip() for part in visible.split(",")]
        if any(i not in by_id for i in ids):
            raise ValueError(f"GPU 不存在或不支持原生 BF16: {visible}")
        cards = [by_id[i] for i in ids]
    if not cards or len({gpu.uuid for gpu in cards}) != len(cards):
        raise ValueError("需要至少一张 GPU，且 GPU 编号不能重复")
    speeds = [positive(i) for i in args.speeds.split(",")] if args.speeds else [1.0] * len(cards)
    if len(speeds) != len(cards):
        raise ValueError("--speeds 的数值个数必须等于所选 GPU 数量")
    return [replace(gpu, speed=speed) for gpu, speed in zip(cards, speeds)]


def task_rows():
    with CATALOG.open(newline="", encoding="utf-8-sig") as handle:
        rows = {row["task_id"]: row for row in csv.DictReader(handle)}
    return {task: rows[task] for task in TIMINGS}


def peak_gib(profile, batch, recompute):
    # Estimate from the 24-clip reference peak, with ~5 GiB of extra headroom.
    # Checkpointed activation size is an estimate until measured on the target GPU.
    clips = batch * (8 if profile == "instance" else 1)
    return 14 + (0.95 if recompute else 3.0) * clips


def time_factor(profile, recipe, gpu):
    batch, recompute = recipe
    batch_penalty = 0.75 + 0.25 * REFERENCE_BATCH[profile] / batch
    return batch_penalty * (1.35 if recompute else 1.0) / gpu.speed


def recipe_for(profile, gpu, locked=None, batch_size=None):
    if locked is not None:
        batch, recompute = locked
        # Keep the resumed batch size and allow recomputation on smaller GPUs.
        options = [(batch, recompute)]
        if not recompute:
            options.append((batch, True))
    else:
        batches = [batch_size] if batch_size is not None else range(1, REFERENCE_BATCH[profile] + 1)
        options = [(batch, recompute) for recompute in (False, True)
                   for batch in batches]
    fits = [recipe for recipe in options if peak_gib(profile, *recipe) + 5 <= gpu.free]
    return min(fits, key=lambda recipe: time_factor(profile, recipe, gpu), default=None)


def planned_minutes(task, progress, max_epochs):
    warmup, steady, expected = TIMINGS[task]
    completed, best_epoch = progress
    target = 20 if max_epochs else min(20, max(expected, completed + 1, best_epoch + 8))
    training = max(0, 2 - completed) * warmup / 2 + max(0, target - max(2, completed)) * steady
    return training, max(0, target - completed) * SAVE_MINUTES


def task_option(task, row, gpu, locked, progress, max_epochs=False):
    profile = row["profile"]
    recipe = recipe_for(profile, gpu, locked.get(task), row.get("batch_size"))
    if recipe is None:
        return None
    compute, save = planned_minutes(task, progress.get(task, (0, 0)), max_epochs)
    return gpu.id, recipe, compute * time_factor(profile, recipe, gpu) + save


def best_two_gpu_assignment(options, starts):
    # The 14-task suite has at most 2**14 partitions, so check every feasible split.
    first, second = starts

    def finish(assignment):
        left, right = starts[first], starts[second]
        for gpu, _, minutes in assignment:
            if gpu == first:
                left += minutes
            else:
                right += minutes
        free_without_job = int(left == 0) + int(right == 0)
        return free_without_job, max(left, right), abs(left - right)

    return min(product(*options), key=finish)


def schedule(rows, devices, locked, progress, max_epochs=False, available_at=None):
    ends = dict.fromkeys((gpu.id for gpu in devices), 0.0)
    ends.update(available_at or {})
    queues = {gpu.id: [] for gpu in devices}
    candidates = {}
    blocked = []
    for task, row in rows.items():
        options = [option for gpu in devices
                   if (option := task_option(task, row, gpu, locked, progress, max_epochs))]
        if options:
            candidates[task] = options
        else:
            blocked.append(task)
    order = sorted(candidates, key=lambda task: -min(item[2] for item in candidates[task]))
    if len(devices) == 2:
        options = best_two_gpu_assignment([candidates[task] for task in order], ends)
    else:
        options = (min(candidates[task], key=lambda item: ends[item[0]] + item[2]) for task in order)
    for task, (gpu, recipe, minutes) in zip(order, options):
        ends[gpu] += minutes
        queues[gpu].append((task, recipe, minutes))
    return queues, ends, blocked


def ready_assignments(ready, queues, pending, locked, progress):
    assignments = {gpu.id: queues[gpu.id][0] for gpu in ready if queues[gpu.id]}
    if len(assignments) == len(ready):
        return assignments

    assigned_gpu = {task: gpu for gpu, (task, _, _) in assignments.items()}
    planned_time = {task: minutes for queue in queues.values() for task, _, minutes in queue}
    choices = {}
    for gpu in ready:
        options = []
        for task, row in pending.items():
            if option := task_option(task, row, gpu, locked, progress):
                options.append((task, *option[1:]))
        # Prefer taking a job whose duration changes least on this GPU.
        choices[gpu.id] = sorted(options, key=lambda item: item[2] - planned_time[item[0]])

    def assign(gpu_id, seen):
        for choice in choices[gpu_id]:
            task = choice[0]
            if task in seen:
                continue
            seen.add(task)
            owner = assigned_gpu.get(task)
            # Move an existing pick only if its GPU can take a different task now.
            if owner is None or assign(owner, seen):
                assigned_gpu[task] = gpu_id
                assignments[gpu_id] = choice
                return True
        return False

    # The time estimate may put every job behind a busy, faster GPU.
    # Fill free compatible GPUs first, including when the estimate prefers waiting.
    for gpu_id in sorted(choices, key=lambda gpu_id: len(choices[gpu_id])):
        if gpu_id not in assignments:
            assign(gpu_id, set())
    return assignments


def hours(minutes):
    hours, minutes = divmod(round(minutes), 60)
    return f"{hours} 小时 {minutes:02d} 分"


def show_plan(rows, gpus, locked, progress, assumed_speed):
    # Preview estimates steady availability after currently running jobs leave.
    planning_gpus = [replace(gpu, free=gpu.total) for gpu in gpus]
    queues, ends, blocked = schedule(rows, planning_gpus, locked, progress)
    _, full_ends, _ = schedule(rows, planning_gpus, locked, progress, max_epochs=True)
    if assumed_speed:
        print("未指定吞吐，按每张卡与 PRO 6000 同等速度估算。不同型号请用 --speeds 校准。")
    for gpu in gpus:
        print(f"GPU {gpu.id} {gpu.name} | 显存 {gpu.free:.1f}/{gpu.total:.1f} GiB | 速度 {gpu.speed:g}x")
        for task, (batch, recompute), minutes in queues[gpu.id]:
            print(f"  {task:<25} batch={batch:>2}  activation checkpointing="
                  f"{'on ' if recompute else 'off'}  {hours(minutes)}")
        print(f"  合计 {hours(ends[gpu.id])}")
    if blocked:
        print(f"按当前显存估算无法安排: {', '.join(blocked)}")
    label = "可安排任务耗时" if blocked else "全部任务墙钟耗时"
    print(f"{label}: 历史早停轮数 {hours(max(ends.values()))} | 跑满 20 轮 {hours(max(full_ends.values()))}")
    return bool(blocked)


def done(folder):
    return (folder / ".finetune-complete").is_file() and all(
        (folder / path).is_file() and (folder / path).stat().st_size
        for path in ("best.pt", "logs/history.csv", "logs/best.csv")
    )


def has_checkpoint(folder):
    return any((folder / f"{name}.pt").is_file() for name in ("latest", "best"))


def saved_recipes(root, state):
    return {task: recipe for task, recipe in state["recipes"].items() if has_checkpoint(root / task)}


def task_progress(folder, row):
    # The CSV is for estimates. The trainer restores actual state from its checkpoint.
    history = folder / "logs/history.csv"
    if not history.is_file() or not has_checkpoint(folder):
        return 0, 0
    with history.open(newline="", encoding="utf-8") as handle:
        recorded = [item for item in csv.DictReader(handle) if item.get("epoch")]
    metric = f"val_{row['best_metric']}"
    scored = [item for item in recorded if item.get(metric) and math.isfinite(float(item[metric]))]
    best = (min if row["best_metric_mode"] == "min" else max)(
        scored, key=lambda item: float(item[metric]), default=None
    )
    return max((int(item["epoch"]) for item in recorded), default=0), int(best["epoch"]) if best else 0


def task_command(row, folder, checkpoint, recipe):
    batch, recompute = recipe
    profile = row["profile"]
    flag = str(recompute).lower()
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        "-m", "app.main", "--fname", str(DEFAULTS / profile / "v2-default.yaml"), "--set",
        f"folder={folder}", f"finetune.pretrained_checkpoint={checkpoint if checkpoint is not None else 'null'}",
        f"data.datasets={json.dumps([row['csv_path']], ensure_ascii=False)}",
        f"data.label_column={row['label_column']}", f"data.num_class={row['num_class']}",
        f"data.task={row['task_type']}", f"finetune.best_metric={row['best_metric']}",
        f"finetune.best_metric_mode={row['best_metric_mode']}",
        *filter(None, row["overrides"].split(";")),
        f"data.batch_size={batch}", f"data.num_workers={8 if profile == 'instance' else 12}",
        f"model.video.use_activation_checkpointing={flag}",
        f"model.audio_gradient_checkpointing={flag}",
        f"model.fusion.feature.gradient_checkpointing={flag}", "meta.save_latest=true",
    ]


def run_signature(rows, checkpoint):
    from app.main import load_config

    configs = {}
    for name, row in rows.items():
        if row["enabled"] != "1" or "va" not in row["modalities"].split("|"):
            raise ValueError(f"{name} 在任务表中未启用 VA")
        if not Path(row["csv_path"]).is_file():
            raise ValueError(f"{name} 缺少数据集 CSV: {row['csv_path']}")
        profile = row["profile"]
        if profile not in configs:
            configs[profile] = load_config(DEFAULTS / profile / "v2-default.yaml")
    config = json.dumps([rows, configs], sort_keys=True, ensure_ascii=False).encode()
    digest = hashlib.sha256(config).hexdigest()
    if checkpoint is None:
        return [None, digest]
    st = checkpoint.stat()
    return [str(checkpoint), st.st_size, st.st_mtime_ns, digest]


def write_state(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def queue_owner(pid, launcher_pids):
    while pid > 1:
        if pid in launcher_pids:
            return pid
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return None


def available_gpus(gpus, active):
    free = {gpu.uuid: gpu.free for gpu in detected_gpus()}
    jobs = {job.process.pid: job for job in active.values()}
    resident = dict.fromkeys(jobs, 0.0)
    if jobs:
        for uuid, pid, memory in smi("compute-apps", "gpu_uuid,pid,used_memory"):
            owner = queue_owner(int(pid), jobs)
            if owner is not None and jobs[owner].gpu.uuid == uuid and memory.isdigit():
                resident[owner] += int(memory) / 1024
    for pid, job in jobs.items():
        # An initializing or frozen job has yet to allocate most of its training peak.
        free[job.gpu.uuid] = free.get(job.gpu.uuid, 0) - max(0, job.peak_gib - resident[pid])
    return [replace(gpu, free=max(0, free.get(gpu.uuid, 0))) for gpu in gpus]


def launch_queue(rows, gpus, root, checkpoint, state, run_lock, active=None, one_job_per_gpu=False):
    state_path = root / "queue.json"
    locked = saved_recipes(root, state)
    active = dict(active or {})
    pending = {task: row for task, row in rows.items() if task not in active and not done(root / task)}
    progress = {task: task_progress(root / task, row) for task, row in pending.items()}
    gpu_locks = {}
    failed = []
    waiting = False
    try:
        while pending or active:
            for task, job in list(active.items()):
                if (status := job.process.poll()) is None:
                    continue
                folder = root / task
                del active[task]
                gpu_id = job.gpu.id
                if gpu_id in gpu_locks and all(other.gpu.id != gpu_id for other in active.values()):
                    gpu_locks.pop(gpu_id).close()
                outputs = ("best.pt", "logs/history.csv", "logs/best.csv")
                if status == 0 and all((folder / file).is_file() and (folder / file).stat().st_size
                                       for file in outputs):
                    (folder / ".finetune-complete").touch()
                    (folder / "latest.pt").unlink(missing_ok=True)
                    print(f"完成 {task}", flush=True)
                else:
                    failed.append(task)
                    print(f"失败 {task} (exit={status})，日志 {folder / 'launch.log'}", flush=True)
            if pending:
                occupied = {job.gpu.id for job in active.values()} if one_job_per_gpu else set()
                ready = [gpu for gpu in available_gpus(gpus, active) if gpu.id not in occupied]
                possible = [replace(gpu, free=gpu.total) for gpu in gpus]
                _, _, blocked = schedule(pending, possible, locked, progress)
                for task in blocked:
                    print(f"所选 GPU 放不下 {task} 的训练配置", flush=True)
                    failed.append(task)
                    del pending[task]
                queues, _, _ = schedule(pending, ready, locked, progress)
                assignments = ready_assignments(ready, queues, pending, locked, progress)
                for gpu in ready:
                    if gpu.id not in assignments:
                        continue
                    gpu_lock = gpu_locks.get(gpu.id)
                    if gpu_lock is None:
                        gpu_lock = Path(f"/tmp/favor-va14-{gpu.uuid}.lock").open("a")
                        try:
                            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            gpu_lock.close()
                            continue
                        gpu_locks[gpu.id] = gpu_lock
                    task, recipe, minutes = assignments[gpu.id]
                    folder = root / task
                    folder.mkdir(exist_ok=True)
                    state["recipes"][task] = recipe
                    write_state(state_path, state)
                    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu.uuid, "TQDM_MININTERVAL": "15"}
                    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                    with (folder / "launch.log").open("a") as log:
                        proc = subprocess.Popen(
                            task_command(pending[task], folder, checkpoint, recipe), env=env,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, pass_fds=(gpu_lock.fileno(), run_lock.fileno()),
                        )
                    active[task] = TrainingJob(gpu, proc, peak_gib(pending[task]["profile"], *recipe))
                    del pending[task]
                    print(f"启动 {task} | GPU {gpu.id} | 可派用显存 {gpu.free:.1f} GiB | "
                          f"batch={recipe[0]} | activation checkpointing={recipe[1]} | "
                          f"预计 {hours(minutes)}", flush=True)
                if pending and not active and not waiting:
                    print("等待 GPU 剩余显存满足待跑任务", flush=True)
                waiting = bool(pending and not active)
            if pending or active:
                time.sleep(5)
    finally:
        for job in active.values():
            if job.process.poll() is None:
                job.process.terminate()
        for job in active.values():
            job.process.wait()
        for lock in gpu_locks.values():
            lock.close()
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="FaVoR-VA v2 预训练权重")
    parser.add_argument("--run-dir", type=Path, help="该次评测的独立输出目录；断点续跑使用相同路径")
    parser.add_argument("--gpus", help="nvidia-smi GPU 编号或 UUID，逗号分隔，默认使用可见的卡")
    parser.add_argument("--speeds", help="与所选 GPUs 一一对应，相对 PRO 6000 的吞吐倍数")
    parser.add_argument("--hardware", help="只估算，按显存 GiB@吞吐倍数输入，如 96@1,48@0.65")
    parser.add_argument("--one-job-per-gpu", action="store_true", help="同一 GPU 同时只运行一个本队列任务")
    parser.add_argument("--keep-default-batch", action="store_true", help="保持单句 24、八句 3 的默认 batch")
    parser.add_argument("--dry-run", action="store_true", help="只预览排程，不创建文件或启动训练")
    args = parser.parse_args()
    preview = args.dry_run or bool(args.hardware)
    if args.hardware and (args.gpus is not None or args.speeds):
        parser.error("--hardware 自带显存和速度，不能和 --gpus 或 --speeds 同用")
    if not preview and not (args.checkpoint and args.run_dir):
        parser.error("启动训练需要 --checkpoint 和 --run-dir")
    checkpoint = args.checkpoint.expanduser().resolve(strict=True) if args.checkpoint else None
    root = args.run_dir.expanduser().resolve() if args.run_dir else None
    if checkpoint and not checkpoint.is_file():
        parser.error("--checkpoint 应指向权重文件")
    os.chdir(ROOT)
    rows = task_rows()
    if args.keep_default_batch:
        rows = {task: {**row, "batch_size": REFERENCE_BATCH[row["profile"]]} for task, row in rows.items()}
    devices = select_gpus(args)
    if preview:
        state_path = root / "queue.json" if root else None
        state = json.loads(state_path.read_text()) if state_path and state_path.is_file() else {"recipes": {}}
        pending = {task: row for task, row in rows.items() if not root or not done(root / task)}
        progress = {task: task_progress(root / task, row) for task, row in pending.items()} if root else {}
        return int(show_plan(pending, devices, saved_recipes(root, state), progress,
                             not (args.speeds or args.hardware)))

    signature = run_signature(rows, checkpoint)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".queue.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = root / "queue.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text())
            if state["signature"] != signature:
                raise ValueError("权重或任务配置发生变化；续跑请恢复原设置，新实验请换 --run-dir")
        else:
            if any(path.name not in {".queue.lock", "queue.tmp"} for path in root.iterdir()):
                raise ValueError("--run-dir 已有其他实验产物，请使用新的目录")
            state = {"signature": signature, "recipes": {}}
            write_state(state_path, state)
        pending = {task: row for task, row in rows.items() if not done(root / task)}
        print(f"完成 {len(rows) - len(pending)}/{len(rows)} 项，待跑 {len(pending)} 项", flush=True)
        progress = {task: task_progress(root / task, row) for task, row in pending.items()}
        show_plan(pending, devices, saved_recipes(root, state), progress, not args.speeds)
        return launch_queue(rows, devices, root, checkpoint, state, run_lock,
                            one_job_per_gpu=args.one_job_per_gpu)


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
