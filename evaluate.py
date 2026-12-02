"""evaluate.py -- retrieval audio -> texte : R@k, MRR, soft R@k@tau ; scopes same / cross / pool.

Requête = représentation finale de l'audio ; galerie = vecteurs texte BRUTS (jamais projetés) des textes uniques
de l'unité évaluée. Positif = texte du même groupe de phrase (même transcription ou même parallel_id).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import log


def _norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def rank_unit(qvec, qdf, tenc, ks, taus, scopes):
    """Retourne (lignes par requête, résumé) pour une unité (requêtes + galerie = leurs textes uniques)."""
    gal = qdf.drop_duplicates(["lang", "text"])[["lang", "text", "gid"]].reset_index(drop=True)
    gvec = _norm(tenc.encode(gal["text"].tolist()))
    q = _norm(np.asarray(qvec, np.float32))
    sims = q @ gvec.T
    gold = _norm(tenc.encode(qdf["text"].tolist()))
    gl, gg = gal["lang"].values, gal["gid"].values
    ql, qg = qdf["lang"].values, qdf["gid"].values
    rows = [dict(audio_path=p, lang=l, gid=g, text=t) for p, l, g, t in
            zip(qdf["audio_path"], qdf["lang"], qdf["gid"], qdf["text"])]
    summary = {}
    for scope in scopes:
        ranks, soft = [], {t: {k: [] for k in ks} for t in taus}
        valid = []
        for i in range(len(q)):
            m = np.ones(len(gal), bool) if scope == "pool" else (gl == ql[i] if scope == "same" else gl != ql[i])
            pos = m & (gg == qg[i])
            ok = bool(pos.any())
            valid.append(ok)
            if not ok:
                ranks.append(np.nan)
                continue
            s = np.where(m, sims[i], -np.inf)
            best = s[pos].max()
            ranks.append(int((s > best).sum()) + 1)
            order = np.argsort(-s)
            gs = gvec @ gold[i]
            for t in taus:
                for k in ks:
                    soft[t][k].append(float(gs[order[:k]].max() >= t))
            if scope == "pool":
                rows[i]["top1_text"] = gal["text"].values[order[0]]
        r = np.array(ranks, float)
        v = ~np.isnan(r)
        for i, x in enumerate(r):
            rows[i][f"rank_{scope}"] = x
        sm = {"n": int(v.sum()), "MRR": float(np.mean(1.0 / r[v])) if v.any() else float("nan")}
        for k in ks:
            sm[f"R@{k}"] = float(np.mean(r[v] <= k)) if v.any() else float("nan")
        for t in taus:
            for k in ks:
                sm[f"softR@{k}@{t}"] = float(np.mean(soft[t][k])) if soft[t][k] else float("nan")
        summary[scope] = sm
    return rows, summary


def evaluate(vecs_by_split, dfs, tenc, cfg, out_dir=None, tag="", splits=None, quick=False):
    """vecs_by_split : {split: (n,d)} ; dfs : {split: DataFrame}. Évalue chaque split séparément puis valid+test.
    Retourne le résumé {unité: {scope: métriques}}."""
    ev = cfg["evaluation"]
    ks = ev["ks"] if not quick else [1, 5]
    taus = ev["soft_tau"] if not quick else []
    scopes = ev["scopes"] if not quick else ["pool"]
    splits = splits or cfg["inference"]["eval_splits"]
    datasets = sorted(set(pd.concat([d["dataset"] for d in dfs.values()]))) if ev["per_dataset"] else [None]
    summary, all_rows = {}, []
    for ds in datasets:
        for sp in splits:
            parts = sp.split("+")
            if not all(p in vecs_by_split for p in parts):
                continue
            qd, qv = [], []
            for p in parts:
                d = dfs[p]
                m = np.ones(len(d), bool) if ds is None else (d["dataset"].values == ds)
                if m.any():
                    qd.append(d[m])
                    qv.append(np.asarray(vecs_by_split[p])[m])
            if not qd:
                continue
            qdf = pd.concat(qd, ignore_index=True)
            rows, sm = rank_unit(np.concatenate(qv), qdf, tenc, ks, taus, scopes)
            name = f"{ds or 'all'}/{sp}"
            summary[name] = sm
            for r in rows:
                r["unit"] = name
            all_rows += rows
            log.info("[%s] %s", name, " | ".join(f"{s}: R@1 {m.get('R@1', float('nan')):.3f} R@5 {m.get('R@5', float('nan')):.3f} "
                                              f"MRR {m['MRR']:.3f} (n={m['n']})" for s, m in sm.items()))
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_rows).to_csv(out / f"retrieval{tag}.csv", index=False)
        json.dump(summary, open(out / f"summary{tag}.json", "w"), indent=2, ensure_ascii=False)
    return summary
