"""data.py -- lecture des CSV, groupes de phrases, recouvrement train/test."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import log

SPLITS = ("train", "valid", "test")


def _norm_text(t):
    return " ".join(str(t).split())


def audio_duration(path):
    """Durée en secondes (NaN si illisible)."""
    try:
        import soundfile as sf
        i = sf.info(path)
        return i.frames / i.samplerate
    except Exception:
        pass
    try:
        import wave
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return float("nan")


def make_gid(row):
    """Groupe de phrase : même parallel_id (traductions incluses), sinon même (dataset, langue, texte)."""
    pid = row["parallel_id"]
    if pid is not None and not (isinstance(pid, float) and np.isnan(pid)) and str(pid) != "":
        return f"{row['dataset']}|p|{pid}"
    return f"{row['dataset']}|t|{row['lang']}|{row['text']}"


def resolve_path(spec):
    """Chemin d'un CSV : une chaîne, ou une liste de candidats (le premier qui existe est utilisé ; None si aucun)."""
    if isinstance(spec, (list, tuple)):
        for c in spec:
            if Path(c).exists():
                return str(c)
        log.warning("Aucun des fichiers candidats n'existe : %s", list(spec))
        return None
    return spec


def _train_part(out, ds):
    """Sous-ensemble du train par PHRASE (hash stable de parallel_id ou de (langue, texte), indépendant de l'ordre et du
    nom du dataset) : `train_fraction: f` garde ~f des phrases (`train_part: head`, défaut) ou le complément
    (`train_part: rest`) ; `train_seed` change le tirage. Sert à comparer « réentraîner » et « étendre le graphe »."""
    f = ds.get("train_fraction")
    if not f or float(f) >= 1:
        return out
    seed = ds.get("train_seed", 0)
    pid = out["parallel_id"]
    key = pid.where(pid.notna(), out["lang"] + "|" + out["text"]).astype(str)
    h = key.map(lambda k: int(hashlib.sha1(f"{seed}|{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    part = ds.get("train_part", "head")
    if part not in ("head", "rest"):
        raise ValueError("train_part doit valoir `head` ou `rest`")
    keep = (h < float(f)) if part == "head" else (h >= float(f))
    log.info("%s/train : partie `%s` de la fraction %.2f : %d audios sur %d", ds["name"], part, float(f), keep.sum(), len(out))
    return out[keep].reset_index(drop=True)


def load_split(ds, split, enc_cfg=None, filter_duration=True, key=None):
    path = resolve_path(ds.get(key or split))
    if not path:
        return None
    cols = {"audio": "audio_path", "text": "text", "lang": "lang", "parallel_id": "parallel_id",
            **(ds.get("columns") or {})}
    df = pd.read_csv(path, sep=ds.get("sep", ","), dtype=str, keep_default_na=False)
    out = pd.DataFrame({"audio_path": df[cols["audio"]], "text": df[cols["text"]].map(_norm_text)})
    out["lang"] = df[cols["lang"]] if cols["lang"] in df else "und"
    out["parallel_id"] = df[cols["parallel_id"]].replace("", np.nan) if cols["parallel_id"] in df else np.nan
    root = ds.get("audio_root")
    if root:
        out["audio_path"] = out["audio_path"].map(lambda p: str(Path(root) / p))
    if ds.get("languages"):
        out = out[out["lang"].isin(ds["languages"])]
    out["dataset"], out["split"] = ds["name"], split
    out["duration"] = df[cols.get("duration", "duration")].astype(float) if cols.get("duration", "duration") in df \
        else out["audio_path"].map(audio_duration)
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    if split == "train":
        out = _train_part(out, ds)
    if filter_duration and enc_cfg and split != "test":     # le test n'est jamais filtré
        d = out["duration"]
        keep = d.isna() | ((d >= enc_cfg["min_duration_s"]) & (d <= enc_cfg["max_duration_s"]))
        if (~keep).any():
            log.info("%s/%s : %d audios hors durée [%.1f, %.1f]s retirés", ds["name"], split, (~keep).sum(),
                     enc_cfg["min_duration_s"], enc_cfg["max_duration_s"])
        out = out[keep].reset_index(drop=True)
    out["gid"] = out.apply(make_gid, axis=1)
    return out


def load_all(cfg):
    """Retourne {split: DataFrame concaténé sur les datasets} ; index global `uid` par split."""
    res = {s: [] for s in SPLITS}
    for ds in cfg["datasets"]:
        for s in SPLITS:
            d = load_split(ds, s, cfg["encoders"])
            if d is not None and len(d):
                res[s].append(d)
    out = {}
    for s, parts in res.items():
        if parts:
            df = pd.concat(parts, ignore_index=True)
            df["uid"] = np.arange(len(df))
            out[s] = df
    if "train" not in out:
        raise ValueError("Pas de split train")
    return out


def overlap_report(data):
    """Part des textes valid/test (même dataset+langue) déjà présents dans le train."""
    key = lambda d: set(zip(d["dataset"], d["lang"], d["text"]))
    tr = key(data["train"])
    rep = {}
    for s in ("valid", "test"):
        if s in data:
            k = key(data[s])
            rep[s] = sum(x in tr for x in k) / max(len(k), 1)
    if "valid" in data and "test" in data:
        a, b = set(data["valid"]["audio_path"]), set(data["test"]["audio_path"])
        rep["valid_test_audio"] = len(a & b) / max(len(b), 1)
    for s, v in rep.items():
        lvl = log.warning if v > 0 else log.info
        lvl("Recouvrement %s : %.1f %%", s, 100 * v)
    return rep


def remove_overlap_groups(train, others):
    """gids du train dont un texte apparaît dans valid/test (à retirer de la référence)."""
    bad = set()
    for o in others:
        bad |= set(zip(o["dataset"], o["lang"], o["text"]))
    mask = [(d, l, t) in bad for d, l, t in zip(train["dataset"], train["lang"], train["text"])]
    return set(train.loc[mask, "gid"])
