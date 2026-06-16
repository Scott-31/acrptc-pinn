"""Lightweight training watchdog — logs progress snapshots to outputs/training_watch.log."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TUNE = OUT / "tune_acrp"
LOG = OUT / "training_watch.log"
INTERVAL_SEC = 1800  # 30 min


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def count_python_jobs() -> int:
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Where-Object { $_.CommandLine -match 'clean_final|tune_' } | "
        "Measure-Object | Select-Object -ExpandProperty Count"
    )
    for exe in (
        Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"),
        Path("powershell.exe"),
    ):
        if exe.name != "powershell.exe" and not exe.exists():
            continue
        try:
            r = subprocess.run(
                [str(exe), "-NoProfile", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if r.returncode == 0:
                return int(r.stdout.strip() or "0")
        except Exception:
            continue
    return -1


def acrp_tune_done() -> tuple[int, list[str]]:
    done: list[str] = []
    for eq in ("burgers", "sharp", "adv_diff", "fisher"):
        for seed in (42, 123, 456):
            p = TUNE / f"best_{eq}_seed{seed}.json"
            if not p.exists():
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if str(d.get("phase", "")).startswith("confirm"):
                done.append(f"{eq}-{seed}")
    return len(done), done


def active_confirm() -> str:
    confirms = sorted(TUNE.glob("confirm_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not confirms:
        return "none"
    p = confirms[0]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        n = len(data) if isinstance(data, list) else len(data.get("results", []))
    except json.JSONDecodeError:
        n = -1
    mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{p.name} {n}/15 mtime={mtime}"


def snapshot() -> str:
    jobs = count_python_jobs()
    done_n, _ = acrp_tune_done()
    confirm = active_confirm()
    summaries = len(list(OUT.glob("*_summary.json")))
    line = (
        f"[{utc_now()}] jobs={jobs} acrp_tune_done={done_n}/12 "
        f"confirm={confirm} battle_summaries={summaries}/12"
    )
    return line


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = snapshot()
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)

    if len(sys.argv) > 1 and sys.argv[1] == "--loop":
        while True:
            time.sleep(INTERVAL_SEC)
            line = snapshot()
            with LOG.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(line, flush=True)
            jobs = int(line.split("jobs=")[1].split()[0])
            if jobs == 0:
                with LOG.open("a", encoding="utf-8") as f:
                    f.write(f"[{utc_now()}] ALERT no training python jobs detected\n")
                print("ALERT: no jobs", flush=True)


if __name__ == "__main__":
    main()
