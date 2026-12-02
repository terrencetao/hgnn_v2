"""pipeline.py -- préparation, entraînement (orphelins / simple), inférence et évaluation d'une exécution."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import asr
from .config import cache_root, log, pick_device, run_dir, save_resolved
from .data import load_all, load_split, overlap_report, remove_overlap_groups
from .evaluate import evaluate
from .features import TextEncoder, get_audio_store
from .graph import GroupGraph, build_graph
from .infer import query_vectors
from .losses import audio_infonce, cosine, infonce
from .model import HGNNModel
from .orphans import Sampler, make_blocks


class SubStore:
    """Vue d'un FeatureStore restreinte à une liste d'indices (validation sous-échantillonnée)."""

    def __init__(self, store, idx):
        self.store, self.idx, self.dim = store, np.asarray(idx), store.dim

    def __len__(self):
        return len(self.idx)

    def batch(self, i, device="cpu"):
        return self.store.batch(self.idx[np.asarray(i)], device)


class ConcatStore:
    """Concatène des FeatureStore (référence = train + CSV d'extension) ; indices globaux consécutifs."""

    def __init__(self, stores):
        self.stores, self.dim = stores, stores[0].dim
        self.off = np.cumsum([0] + [len(s) for s in stores])

    def __len__(self):
        return int(self.off[-1])

    def batch(self, idx, device="cpu"):
        idx = np.asarray(idx, dtype=np.int64)
        parts = [(self.stores[k], idx - self.off[k], (idx >= self.off[k]) & (idx < self.off[k + 1]))
                 for k in range(len(self.stores))]
        L = max(int(s.lengths[i[m]].max()) for s, i, m in parts if m.any())
        x = torch.zeros(len(idx), L, self.dim, dtype=torch.float16)
        mk = torch.zeros(len(idx), L, dtype=torch.bool)
        for s, i, m in parts:
            if m.any():
                xs, ms = s.batch(i[m])
                x[torch.as_tensor(m), :xs.shape[1]] = xs
                mk[torch.as_tensor(m), :ms.shape[1]] = ms
        return x.to(device), mk.to(device)


def get_reference(ctx):
    """(graphe, store, groupes exclus) de RÉFÉRENCE à l'inférence : train, éventuellement étendu par
    inference.extend (CSV supplémentaires, ex. données de la langue cible), sans toucher aux poids du modèle."""
    cfg = ctx.cfg
    ext = cfg["inference"]["extend"]
    if not ext:
        return ctx.graph, ctx.stores["train"], ctx.bad_groups
    if getattr(ctx, "_ref", None) is None:
        dfs, stores = [ctx.data["train"]], [ctx.stores["train"]]
        for i, ds in enumerate(ext):
            d = load_split(ds, "train", cfg["encoders"], key="csv" if "csv" in ds else "train")
            if d is None or not len(d):
                raise ValueError(f"inference.extend[{i}] : CSV vide ou manquant (clé `csv` ou `train`)")
            d["split"] = f"ext{i}"
            dfs.append(d)
            stores.append(get_audio_store(d, "train", cfg, ctx.dev_extract))   # même clé de cache que le train du dataset
            ov = {s: len(set(zip(d["lang"], d["text"])) & set(zip(ctx.data[s]["lang"], ctx.data[s]["text"])))
                  for s in ("valid", "test") if s in ctx.data}
            lvl = log.warning if any(ov.values()) else log.info
            lvl("Extension %s : %d audios ; textes en commun avec valid/test : %s", ds["name"], len(d), ov)
        ref = pd.concat(dfs, ignore_index=True)
        graph = build_graph(ref, ctx.tenc, cfg)
        bad = None
        if cfg["graph"]["remove_test_overlap"]:
            bad = remove_overlap_groups(ref, [ctx.data[s] for s in ("valid", "test") if s in ctx.data])
        ctx._ref = (graph, ConcatStore(stores), bad)
    return ctx._ref


class Ctx:
    """Tout ce qui est partagé par entraînement / inférence : données, encodeurs, features, graphe."""
    pass


def prepare(cfg, need_graph=None, splits=("train", "valid", "test")):
    c = Ctx()
    c.cfg = cfg
    c.dev_extract = pick_device(cfg["run"]["device"]["extract"])
    c.data = load_all(cfg)
    c.overlap = overlap_report(c.data)
    c.tenc = TextEncoder(cfg, c.dev_extract)
    c.stores = {s: get_audio_store(c.data[s], s, cfg, c.dev_extract) for s in splits if s in c.data}
    # le mode knn n'utilise pas le HGNN mais a besoin du graphe de référence (textes/audios du train), même pour layers=0
    need_graph = ((cfg["model"]["hgnn"]["layers"] > 0 or cfg["inference"]["mode"] == "knn")
                  if need_graph is None else need_graph)
    c.graph = build_graph(c.data["train"], c.tenc, cfg) if need_graph else None
    c.bad_groups = None
    if cfg["graph"]["remove_test_overlap"]:
        c.bad_groups = remove_overlap_groups(c.data["train"], [c.data[s] for s in ("valid", "test") if s in c.data])
        log.info("Groupes de référence retirés pour recouvrement : %d", len(c.bad_groups))
    return c


def build_model(cfg, audio_dim, d):
    h = cfg["model"]["hgnn"]
    return HGNNModel(audio_dim, d, layers=h["layers"], dropout=h["dropout"], residual=h["residual"])


# ------------------------------------------------------------------ requêtes (valid / test / train)
def split_vectors(model, ctx, device, splits, seed=0, max_samples=None):
    """Représentations finales par split selon cfg.inference.mode ; retourne ({split: vecs}, {split: df})."""
    cfg = ctx.cfg
    rng = np.random.default_rng(seed)
    out, dfs = {}, {}
    for s in splits:
        if s not in ctx.data:
            continue
        df, store = ctx.data[s], ctx.stores[s]
        if max_samples and len(df) > max_samples:
            idx = np.sort(np.random.default_rng(0).choice(len(df), max_samples, replace=False))
            df, store = df.iloc[idx].reset_index(drop=True), SubStore(store, idx)
        inf_ = cfg["inference"]
        ref_ok = model.L > 0 or inf_["mode"] == "knn"          # knn : pas de HGNN requis (modèle sans graphe accepté)
        hyps = (asr.transcribe(df, cfg, device)
                if (inf_["mode"] == "whisper" or inf_.get("use_asr")) and ref_ok else None)
        rg, rstore, rbad = get_reference(ctx) if ref_ok else (None, None, None)
        out[s] = query_vectors(model, rg, rstore, store, df, cfg, device, ctx.tenc, hyps=hyps,
                               bad_groups=rbad if s != "train" else None,
                               own_group_exclude=(s == "train"), rng=rng)
        dfs[s] = df
    return out, dfs


def valid_metric(model, ctx, device, seed, name="valid_R1_pool"):
    t = ctx.cfg["train"]
    vecs, dfs = split_vectors(model, ctx, device, ["valid"], seed, t["valid_max_samples"])
    if "valid" not in vecs:
        return None, {}
    sm = evaluate(vecs, dfs, ctx.tenc, ctx.cfg, splits=["valid"], quick=True)
    vals = [v["pool"]["R@1" if "R1" in name else "MRR"] for k, v in sm.items() if k.endswith("/valid")]
    return float(np.mean(vals)), sm


# ------------------------------------------------------------------ entraînement
def _anchors(ctx, gids_int):
    """Vecteur texte brut (ancre) de chaque audio du train : son propre texte."""
    if ctx.graph is not None:
        return ctx.graph.text_vec[ctx.graph.audio_text]
    return ctx.tenc.encode(ctx.data["train"]["text"].tolist())


def group_order(gid_int, rng, size=2):
    """Ordre d'un époque qui place ensemble `size` audios du même groupe (les audios d'un groupe sont mélangés puis
    découpés en blocs de `size`, tous les blocs sont mélangés) : les lots contiennent ainsi des paires positives
    audio-audio. Tous les audios sont vus une fois par époque."""
    by = {}
    for i, g in enumerate(gid_int):
        by.setdefault(int(g), []).append(i)
    units = []
    for idx in by.values():
        idx = [int(i) for i in rng.permutation(idx)]
        units += [idx[j:j + size] for j in range(0, len(idx), size)]
    rng.shuffle(units)
    return np.array([i for u in units for i in u], dtype=np.int64)


def train_one(ctx, seed, rdir):
    cfg, t = ctx.cfg, ctx.cfg["train"]
    dev = pick_device(cfg["run"]["device"]["train"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = ctx.data["train"]
    store = ctx.stores["train"]
    model = build_model(cfg, store.dim, ctx.tenc.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=t["optimizer"]["lr"], weight_decay=t["optimizer"]["weight_decay"])
    gid_int = pd.factorize(train["gid"])[0]
    anchors = torch.as_tensor(_anchors(ctx, gid_int), dtype=torch.float32)
    graph = ctx.graph
    use_graph = model.L > 0
    orphan = t["mode"] == "orphan" and use_graph
    if t["mode"] == "orphan" and not use_graph:
        log.warning("layers=0 : pas de graphe, entraînement simple.")
    if use_graph and t["mode"] == "simple" and cfg["inference"]["mode"] != "whisper":
        log.warning("train.mode=simple avec HGNN et inférence %s : le texte de l'exemple est dans ses propres arêtes "
                    "à l'entraînement (fuite) ; n'a de sens qu'avec inference.mode=whisper.", cfg["inference"]["mode"])
    ov = ctx.overlap
    sel = t["select"]
    if ov.get("valid_test_audio", 0) > 0.5 and sel == "best":
        log.warning("valid et test se recouvrent à %.0f %% : sélection du checkpoint forcée à `last`.",
                    100 * ov["valid_test_audio"])
        sel = "last"
    if "valid" not in ctx.data and sel == "best":
        log.warning("Pas de split valid : sélection `last`.")
        sel = "last"
    sampler = Sampler(graph, cfg, rng) if use_graph else None
    sg = t["subgraph"]
    fan = sg["num_neighbors"] if sg["enabled"] else None
    hyp_vec = None
    if orphan and t["orphan"]["stage2"]:
        hyp_vec = ctx.tenc.encode(asr.transcribe(train, cfg, dev))
    oc = t["orphan"]
    h0w = float(t["loss"].get("h0_weight", 0.0))
    aa = t.get("aa", {})
    aa_w, aa_n = float(aa.get("weight", 0.0)), int(aa.get("group_size", 2))
    aa_samp = (aa_w > 0 or bool(aa.get("sampler", False))) and not use_graph
    fractions = oc["fractions"] if oc["schedule"] == "adaptive" else [oc["fraction"]]
    fi, since_adv = 0, 0
    best, best_state, bad_ep, hist = -np.inf, None, 0, []
    t0 = time.time()
    G = graph.G if use_graph else 0
    for ep in range(1, t["epochs"] + 1):
        model.train()
        if orphan:
            plans = []
            for blk in make_blocks(G, fractions[fi], rng):
                m = np.zeros(G, bool)
                m[blk] = True
                aud = np.where(m[graph.audio_group])[0]
                rng.shuffle(aud)
                plans.append((m, aud))
        else:
            aud = group_order(gid_int, rng, aa_n) if aa_samp else rng.permutation(len(train))
            plans = [(np.zeros(G, bool), aud)]
        tot, nb, step = 0.0, 0, 0
        opt.zero_grad()
        for m, aud in plans:
            for s in range(0, len(aud), t["batch_size"]):
                b = aud[s:s + t["batch_size"]]
                if len(b) < 2 and t["loss"]["name"] == "infonce":
                    continue
                iso = set(b[rng.random(len(b)) < oc["isolated_share"]].tolist()) if orphan else set()
                if use_graph:
                    def fn(node, hop):
                        extra = (hyp_vec[node], 1.0) if (hyp_vec is not None and hop == 0 and node not in iso) else None
                        f = None if fan is None else fan[min(hop, len(fan) - 1)]
                        return sampler.sources(node, m, isolated=(node in iso and hop == 0), fanout=f, extra_text=extra)
                    top, levels = model.encode_nodes(b.tolist(), fn, store, dev, detach_hop2=sg["detach_hop2"])
                    H0, p0 = levels[0]
                    h0b = torch.stack([H0[p0[int(n)]] for n in b])
                    if iso:
                        h = torch.stack([h0b[i] if int(n) in iso else top[i] for i, n in enumerate(b)])
                    else:
                        h = top
                else:
                    x, mk = store.batch(b, dev)
                    h = model.encode_audio(x, mk)
                    h0b = None
                tv = anchors[b].to(dev)
                gt = torch.as_tensor(gid_int[b], device=dev)

                def _l(hh):
                    if t["loss"]["name"] == "infonce":
                        return infonce(hh, tv, gt, t["loss"]["tau"], t["loss"]["symmetric"],
                                       t["loss"]["mask_false_negatives"])
                    return cosine(hh, tv)
                loss = _l(h)
                if aa_w > 0 and not use_graph:
                    loss = loss + aa_w * audio_infonce(h, gt, t["loss"]["tau"])     # audio<->audio, même groupe
                if h0w > 0 and h0b is not None:
                    loss = loss + h0w * _l(h0b)    # loss auxiliaire sur le vecteur de départ h0
                (loss / oc["accum_steps"]).backward()
                step += 1
                if step % oc["accum_steps"] == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t["optimizer"]["grad_clip"])
                    opt.step()
                    opt.zero_grad()
                tot, nb = tot + loss.item(), nb + 1
        if step % oc["accum_steps"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["optimizer"]["grad_clip"])
            opt.step()
            opt.zero_grad()
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1), "fraction": fractions[fi] if orphan else None,
               "time_s": round(time.time() - t0, 1)}
        stop = False
        if ep % t["valid_every"] == 0 and "valid" in ctx.data:
            met, _ = valid_metric(model, ctx, dev, seed, t["select_metric"])
            rec["valid_metric"] = met
            if met is not None and met > best + 1e-9:
                best, bad_ep, since_adv = met, 0, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_ep += 1
                since_adv += 1
            if orphan and oc["schedule"] == "adaptive" and since_adv >= oc["adaptive_patience"] and fi < len(fractions) - 1:
                fi, since_adv = fi + 1, 0
                log.info("Adaptive : fraction d'orphelins -> %.2f", fractions[fi])
            if sel == "best" and t["patience"] and bad_ep >= t["patience"]:
                stop = True
        hist.append(rec)
        log.info("ep %3d | loss %.4f | %s | %.0fs", ep, rec["train_loss"],
                 f"{t['select_metric']} {rec['valid_metric']:.4f}" if rec.get("valid_metric") is not None else "—",
                 rec["time_s"])
        if stop:
            log.info("Arrêt anticipé (patience %d)", t["patience"])
            break
    torch.save({"state": model.state_dict(), "audio_dim": store.dim, "d": ctx.tenc.dim, "layers": model.L,
                "epoch": ep}, rdir / "last.pt")
    if sel == "best" and best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state": model.state_dict(), "audio_dim": store.dim, "d": ctx.tenc.dim, "layers": model.L,
                "selected": sel, "best_metric": None if best == -np.inf else best}, rdir / "model.pt")
    json.dump(hist, open(rdir / "history.json", "w"), indent=1)
    return model


def load_model(cfg, ctx, rdir):
    ck = torch.load(rdir / "model.pt", map_location="cpu")
    m = build_model(cfg, ck["audio_dim"], ck["d"])
    m.load_state_dict(ck["state"])
    return m


# ------------------------------------------------------------------ inférence + évaluation
def infer_and_save(ctx, model, rdir, seed, res=None):
    res = res or rdir / "results"
    cfg = ctx.cfg
    dev = pick_device(cfg["run"]["device"]["infer"])
    model = model.to(dev)
    need = sorted({p for s in cfg["inference"]["eval_splits"] for p in s.split("+")})
    vecs, dfs = split_vectors(model, ctx, dev, need, seed)
    for s, v in vecs.items():
        np.save(res / f"vectors_{s}.npy", v)
    return vecs, dfs


def cascade_vectors(ctx, rdir, res=None):
    res = res or rdir / "results"
    cfg = ctx.cfg
    dev = pick_device(cfg["run"]["device"]["infer"])
    need = sorted({p for s in cfg["inference"]["eval_splits"] for p in s.split("+")})
    vecs, dfs = {}, {}
    for s in need:
        if s in ctx.data:
            hyps = asr.transcribe(ctx.data[s], cfg, dev)
            vecs[s] = ctx.tenc.encode(hyps)
            dfs[s] = ctx.data[s]
            np.save(res / f"vectors_{s}.npy", vecs[s])
    return vecs, dfs


def _needed(ctx):
    return sorted({p for s in ctx.cfg["inference"]["eval_splits"] for p in s.split("+") if p in ctx.data})


def _has_vectors(ctx, res):
    return all((res / f"vectors_{s}.npy").exists() for s in _needed(ctx))


def load_saved_vectors(ctx, res):
    if not _has_vectors(ctx, res):
        return None, None
    log.info("Vecteurs d'inférence rechargés depuis %s", res)
    vecs = {s: np.load(res / f"vectors_{s}.npy") for s in _needed(ctx)}
    return vecs, {s: ctx.data[s] for s in vecs}


def run_all(cfg, seed, steps=("train", "infer", "evaluate"), date=None, rdir=None, tag=None):
    """tag : écrit les résultats dans results_<tag>/ (ré-inférence d'un run existant avec d'autres réglages
    d'inférence, p.ex. avec ou sans extension de graphe) ; rdir : dossier du run existant."""
    rdir = Path(rdir) if rdir else run_dir(cfg, seed, date)
    res = rdir / (f"results_{tag}" if tag else "results")
    res.mkdir(parents=True, exist_ok=True)
    if not tag:
        save_resolved(cfg, rdir)
    else:
        import yaml
        yaml.safe_dump(cfg["inference"], open(res / "inference.resolved.yaml", "w"), sort_keys=False, allow_unicode=True)
    method = cfg["run"]["method"]
    t0 = time.time()
    ctx = prepare(cfg)
    model = None
    reuse = "evaluate" in steps and "infer" not in steps and "train" not in steps and _has_vectors(ctx, res)
    if method != "cascade" and not reuse:
        model = train_one(ctx, seed, rdir) if "train" in steps else load_model(cfg, ctx, rdir)
    vecs = dfs = None
    if "evaluate" in steps and "infer" not in steps:        # réutilise les vecteurs enregistrés par `infer`
        vecs, dfs = load_saved_vectors(ctx, res)
    if vecs is None and ("infer" in steps or "evaluate" in steps):
        vecs, dfs = cascade_vectors(ctx, rdir, res) if method == "cascade" else infer_and_save(ctx, model, rdir, seed, res)
    summary = {}
    if "evaluate" in steps:
        summary = evaluate(vecs, dfs, ctx.tenc, cfg, out_dir=res)
    from .runs import append_index
    append_index(cfg, seed, rdir, summary, time.time() - t0, tag)
    return rdir, summary
