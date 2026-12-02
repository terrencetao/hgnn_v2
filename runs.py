"""runs.py -- index global des exécutions et agrégation moyenne ± écart-type sur les seeds."""
import csv
import json
import time
from pathlib import Path

import numpy as np

from .config import config_hash, dataset_tag


def _headline(summary):
    """Métriques de tête : R@1/R@5/MRR du scope pool, par unité."""
    out = {}
    for unit, sc in summary.items():
        p = sc.get("pool") or next(iter(sc.values()))
        for k in ("R@1", "R@5", "MRR"):
            if k in p:
                out[f"{unit}:{k}"] = round(p[k], 4)
    return out


def append_index(cfg, seed, rdir, summary, seconds, tag=None):
    f = Path(cfg["run"]["output_root"]) / "runs_index.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "id": f"{Path(rdir).parent.name}/seed{seed}" + (f"#{tag}" if tag else ""),
           "dataset": dataset_tag(cfg), "method": cfg["run"]["method"], "hash": config_hash(cfg),
           "audio_enc": cfg["encoders"]["audio"]["name"], "text_enc": cfg["encoders"]["text"]["name"],
           "inference": cfg["inference"]["mode"] + ("+ext" if cfg["inference"]["extend"] else ""), "tag": tag or "", "layers": cfg["model"]["hgnn"]["layers"], "seed": seed,
           "path": str(rdir), "seconds": round(seconds, 1), "status": "ok" if summary else "no_eval",
           "metrics": json.dumps(_headline(summary))}
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def aggregate(output_root):
    """Moyenne ± écart-type par (dataset, méthode, hash) sur les seeds, écrit runs_aggregate.csv."""
    root = Path(output_root)
    groups = {}
    for p in root.glob("*/*/*/seed*/results*/summary.json"):
        sub = p.parts[-2].replace("results", "") or ""
        key = (p.parts[-6], p.parts[-5], p.parts[-4] + (f"#{sub.strip('_')}" if sub else ""))
        groups.setdefault(key, []).append(json.load(open(p)))
    rows = []
    for (ds, m, run), summaries in sorted(groups.items()):
        per = {}
        for s in summaries:
            for k, v in _headline(s).items():
                per.setdefault(k, []).append(v)
        row = {"dataset": ds, "method": m, "run": run, "n_seeds": len(summaries)}
        for k, v in per.items():
            row[k] = f"{np.mean(v):.4f} ± {np.std(v):.4f}"
        rows.append(row)
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(root / "runs_aggregate.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return rows
