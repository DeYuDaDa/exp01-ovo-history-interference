"""Run one experiment command on a GPU after checking capacity under its lock."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def rows(flag):
    result = subprocess.run(
        ['nvidia-smi', flag, '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=12,
    )
    return [tuple(value.strip() for value in row) for row in csv.reader(result.stdout.splitlines())]


def idle_cards():
    gpus = rows('--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu')
    occupied = {uuid for uuid, _ in rows('--query-compute-apps=gpu_uuid,pid')}
    candidates = []
    for uuid, name, total, used, util in gpus:
        if (name.startswith(('NVIDIA A40', 'NVIDIA A100')) and uuid not in occupied
                and int(total) >= 45000 and int(used) <= 16 and int(util) == 0):
            candidates.append((uuid, name))
    return candidates


def memory_cards(reserve_percent, budget_mib):
    gpus = rows('--query-gpu=index,uuid,name,memory.total,memory.free')
    ranked, headroom = [], {}
    for index, uuid, name, total, free in gpus:
        if not name.startswith(('NVIDIA A40', 'NVIDIA A100')):
            continue
        reserve = (int(total) * reserve_percent + 99) // 100
        usable = int(free) - reserve
        headroom[index] = usable
        if usable >= budget_mib:
            ranked.append((usable, uuid, name))
    return [(uuid, name) for _, uuid, name in sorted(ranked, reverse=True)], headroom


def priority_pending(path):
    if path is None:
        return False
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lock-dir', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=15)
    parser.add_argument('--stop-file', type=Path, help='Stop waiting when this completion marker exists')
    parser.add_argument('--gpu-uuid', action='append', help='Allow this GPU UUID (repeat to allow multiple GPUs)')
    parser.add_argument('--reserve-percent', type=int, help='Override the memory reservation for this command')
    parser.add_argument('--job-budget-mib', type=int, help='Override the measured job memory budget')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('A command must follow --')
    script_dir = Path(__file__).resolve().parent
    policy_file = script_dir.parent / 'configs' / 'gpu_memory.json'
    policy = json.loads(policy_file.read_text(encoding='utf-8')) if policy_file.is_file() else {}
    configured_scripts = policy.get('scripts', [policy['script']] if 'script' in policy else [])
    scheduler_script = next((script for script in configured_scripts if str(script_dir / script) in command), None)
    memory_policy = policy if scheduler_script else None
    priority_name = policy.get('defer_while_locked', {}).get(scheduler_script)
    priority_lock = script_dir.parent / 'logs' / priority_name if priority_name else None
    if (args.reserve_percent is not None or args.job_budget_mib is not None) and not memory_policy:
        parser.error('A per-command memory override requires a configured memory policy')
    if memory_policy:
        reserve = args.reserve_percent if args.reserve_percent is not None else int(memory_policy['reserve_percent'])
        budget = args.job_budget_mib if args.job_budget_mib is not None else int(memory_policy['job_budget_mib'])
        if not 0 < reserve < 100 or budget <= 0:
            parser.error('Invalid GPU memory reservation or job budget')
        print(f'GPU memory policy: reserve {reserve}% of each card, job budget {budget} MiB', flush=True)
    args.lock_dir.mkdir(parents=True, exist_ok=True)
    previous = set()
    next_status = 0
    while True:
        if args.stop_file is not None and args.stop_file.exists():
            print(f'GPU wait ended because {args.stop_file} exists', flush=True)
            return
        try:
            if priority_pending(priority_lock):
                if time.monotonic() >= next_status:
                    print(f'{time.strftime("%FT%T%z")} waiting for Qwen3-VL supplementary GPU priority', flush=True)
                    next_status = time.monotonic() + 300
                time.sleep(args.poll_seconds)
                continue
            candidates, headroom = memory_cards(reserve, budget) if memory_policy else (idle_cards(), {})
            for uuid, name in candidates:
                if args.gpu_uuid and uuid not in args.gpu_uuid:
                    continue
                if not memory_policy and uuid not in previous:
                    continue
                with (args.lock_dir / uuid).open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    current = memory_cards(reserve, budget)[0] if memory_policy else idle_cards()
                    if (uuid, name) not in current or priority_pending(priority_lock):
                        continue
                    print(f'{time.strftime("%FT%T%z")} starting on {uuid}, {name}', flush=True)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                    raise SystemExit(subprocess.call(command, env=env, pass_fds=(lock.fileno(),)))
            previous = {uuid for uuid, _ in candidates}
            if time.monotonic() >= next_status:
                if memory_policy:
                    print(f'{time.strftime("%FT%T%z")} waiting for {budget} MiB after reservation, '
                          f'per-card headroom in MiB {headroom}', flush=True)
                else:
                    print(f'{time.strftime("%FT%T%z")} waiting for an idle GPU, candidates {candidates}',
                          flush=True)
                next_status = time.monotonic() + 300
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            previous = set()
            print(f'GPU check failed: {error}', flush=True)
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
