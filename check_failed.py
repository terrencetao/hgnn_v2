#!/usr/bin/env python
"""Liste les runs en échec ou incomplets (lecture seule, ne modifie rien ni ne relance rien).
Usage (depuis le dossier parent de hgnn_v2/, ou n'importe où) :
    python hgnn_v2/check_failed.py                     # runs/, logs/, 7 derniers jours
    python hgnn_v2/check_failed.py --root runs --logs logs --days 14
1) jobs SLURM FAILED / TIMEOUT / OUT_OF_MEMORY / CANCELLED / NODE_FAIL (sacct)
2) logs contenant une erreur (Traceback, out of memory, Killed, time limit...)
3) dossiers de run sans summary.json : run jamais terminé, ou variante d'inférence (results_<tag>) incomplète
"""
import argparse
import getpass
import re
import subprocess
import time
from pathlib import Path

BAD_STATES = ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE")
PATTERNS = [("OOM", re.compile(r"out of memory|OutOfMemory|CUBLAS_STATUS_ALLOC", re.I)),
            ("KILLED/TIME", re.compile(r"\bKilled\b|DUE TO TIME LIMIT|oom-kill|slurmstepd: error", re.I)),
            ("EXCEPTION", re.compile(r"Traceback \(most recent call last\)")),
            ("ERROR", re.compile(r"^(\w+Error|\w+Exception|RuntimeError|ValueError|FileNotFoundError)\b.*", re.M))]


def slurm(days):
    print(f"\n=== 1) Jobs SLURM en échec (depuis {days} j) ===")
    try:
        out = subprocess.run(["sacct", "-u", getpass.getuser(), "-S", f"now-{days}days", "-X", "-n", "-P",
                              "--format=JobID,JobName,State,Elapsed,ExitCode,Start"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception as e:                                          # sacct absent (nœud sans slurm)
        print(f"  sacct indisponible : {e}")
        return
    rows = [l.split("|") for l in out.strip().splitlines() if l.strip()]
    bad = [r for r in rows if any(r[2].startswith(s) for s in BAD_STATES)]
    for r in sorted(bad, key=lambda r: r[5]):
        print(f"  {r[0]:<16} {r[1]:<34} {r[2]:<14} durée {r[3]:<9} code {r[4]:<6} début {r[5]}")
    print(f"  -> {len(bad)} job(s) en échec sur {len(rows)}")


def logs(logdir, days):
    print(f"\n=== 2) Logs avec erreur ({logdir}/) ===")
    d = Path(logdir)
    if not d.is_dir():
        print("  dossier introuvable")
        return
    limit = time.time() - days * 86400
    n = 0
    for f in sorted(d.glob("*.out")) + sorted(d.glob("*.err")):
        if f.stat().st_mtime < limit:
            continue
        txt = f.read_text(errors="ignore")
        hit = [name for name, pat in PATTERNS if pat.search(txt)]
        if not hit:
            continue
        n += 1
        err = [l for l in txt.splitlines() if re.search(r"Error|Exception|out of memory|Killed|TIME LIMIT", l, re.I)]
        print(f"  {f.name:<52} {','.join(sorted(set(hit)))}")
        if err:
            print(f"      dernière ligne : {err[-1].strip()[:150]}")
    print(f"  -> {n} log(s) avec erreur")


def runs(root):
    print(f"\n=== 3) Runs sans summary.json ({root}/) ===")
    r = Path(root)
    if not r.is_dir():
        print("  dossier introuvable")
        return
    never, partial = [], []
    for seed in sorted(r.glob("*/*/*/seed*")):
        if not seed.is_dir():
            continue
        res = sorted(p for p in seed.glob("results*") if p.is_dir())
        ds, method, run = seed.parts[-4], seed.parts[-3], seed.parts[-2]
        label = f"{ds}/{method}/{run}/{seed.name}"
        if not any((p / "summary.json").exists() for p in res):
            never.append((label, "aucun results*/ complet" if res else "aucun results*/"))
        for p in res:
            if not (p / "summary.json").exists():
                partial.append(f"{label}/{p.name}")
    print(f"  Jamais terminés ({len(never)}) :")
    for l, why in never:
        print(f"    {l}   [{why}]")
    print(f"  Variantes incomplètes ({len(partial)}) :")
    for l in partial:
        print(f"    {l}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()
    slurm(a.days)
    logs(a.logs, a.days)
    runs(a.root)
