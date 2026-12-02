"""config.py -- YAML, valeurs par défaut, validation, hash et dossiers d'exécution."""
import copy
import datetime as _dt
import hashlib
import json
import logging
from pathlib import Path

import yaml

log = logging.getLogger("hgnn_v2")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

METHODS = ("hgnn", "ablation_nohgnn", "samu_style", "sense_style", "cascade")

DEFAULTS = {
    "run": {"name": "run", "method": "hgnn", "seed": [0], "output_root": "runs",
            "device": {"extract": "auto", "train": "auto", "infer": "auto"}},
    "datasets": [],
    "encoders": {
        "audio": {"name": "xlsr", "checkpoint": "facebook/wav2vec2-xls-r-300m", "layer": -1, "fp16_cache": True},
        "text": {"name": "labse", "checkpoint": "sentence-transformers/LaBSE"},
        "extract_batch_size": 8, "max_duration_s": 30.0, "min_duration_s": 0.3,
        "audio_norm": "maxabs", "sampling_rate": 16000, "num_workers": 2,
    },
    "graph": {
        "text_to_audio": True, "audio_to_audio": True, "group_weight": 1.0,
        "similarity": {"threshold": 0.8, "top_k": 5, "min_sim": 0.3, "max_sim": None,
                       "store_factor": 2, "max_audio_per_group": 2},
        "remove_test_overlap": False,
    },
    "model": {"pooling": "attentive", "proj_activation": "tanh",
              "hgnn": {"layers": 2, "aggr": "mean", "dropout": 0.1, "residual": True}},
    "train": {
        "loss": {"name": "infonce", "tau": 0.07, "symmetric": False, "mask_false_negatives": True,
                 "h0_weight": 0.0},   # >0 : InfoNCE auxiliaire sur h0 (vecteur de départ des audios)
        # InfoNCE audio<->audio entre audios du même groupe (modèle sans graphe, train.mode=simple) :
        # weight > 0 l'active ; sampler=True regroupe les audios d'un groupe dans le même lot (contrôle à weight=0) ;
        # group_size = nombre d'audios d'un groupe placés ensemble dans un lot.
        "aa": {"weight": 0.0, "group_size": 2, "sampler": False},
        "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-5, "grad_clip": 1.0},
        "epochs": 100, "batch_size": 64, "mode": "orphan",
        "orphan": {"fraction": 0.3, "schedule": "rotate", "fractions": [0.5, 0.3, 0.1], "adaptive_patience": 5,
                   "isolated_share": 0.1, "accum_steps": 1, "stage2": False},
        "patience": 20, "select": "best", "select_metric": "valid_R1_pool", "valid_every": 1,
        "valid_max_samples": None,
        "subgraph": {"enabled": True, "num_neighbors": [5, 2], "detach_hop2": True},
    },
    "inference": {
        "extend": [],     # CSV supplémentaires ajoutés au graphe de référence (sans réentraîner)
        "mode": "refine", "knn_alpha": 0.5, "top_k": 5, "min_sim": 0.3, "n_iter": 1, "use_audio_neighbors": True,
        "eval_splits": ["train", "valid", "test", "valid+test"],
        "whisper": {"model": "openai/whisper-large-v3", "language": None, "cache": True, "batch_size": 8},
    },
    "evaluation": {"ks": [1, 5, 10], "soft_tau": [0.7, 0.8, 0.9], "scopes": ["same", "cross", "pool"],
                   "per_dataset": True},
}

# méthodes sans graphe : réglages imposés
PRESETS = {
    "ablation_nohgnn": {"model": {"hgnn": {"layers": 0}}, "train": {"mode": "simple"},
                        "inference": {"mode": "isolated"}},
    "samu_style": {"model": {"hgnn": {"layers": 0}}, "train": {"mode": "simple", "loss": {"name": "cosine"}},
                   "inference": {"mode": "isolated"}},
    "sense_style": {"model": {"hgnn": {"layers": 0}}, "train": {"mode": "simple", "loss": {"name": "cosine"}},
                    "inference": {"mode": "isolated"}},
    "cascade": {"model": {"hgnn": {"layers": 0}}, "inference": {"mode": "whisper"}},
}


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve(cfg, method=None):
    """Fusionne défauts + YAML + preset de méthode, puis valide."""
    c = deep_merge(DEFAULTS, cfg)
    if method:
        c["run"]["method"] = method
    m = c["run"]["method"]
    if m not in METHODS:
        raise ValueError(f"run.method doit être dans {METHODS} (reçu {m!r})")
    if m in PRESETS:
        c = deep_merge(c, PRESETS[m])
    if not isinstance(c["run"]["seed"], (list, tuple)):
        c["run"]["seed"] = [c["run"]["seed"]]
    if not c["datasets"]:
        raise ValueError("Aucun dataset dans le YAML (clé `datasets`).")
    t = c["train"]
    if t["mode"] not in ("orphan", "simple"):
        raise ValueError("train.mode : orphan | simple")
    if t["loss"]["name"] not in ("infonce", "cosine"):
        raise ValueError("train.loss.name : infonce | cosine")
    if t["loss"]["h0_weight"] < 0:
        raise ValueError("train.loss.h0_weight >= 0")
    aa = t.get("aa", {})
    if aa.get("weight", 0) < 0 or int(aa.get("group_size", 2)) < 2:
        raise ValueError("train.aa : weight >= 0 et group_size >= 2")
    if (aa.get("weight", 0) > 0 or aa.get("sampler")) and c["model"]["hgnn"]["layers"] > 0:
        raise ValueError("train.aa (InfoNCE audio-audio) n'est défini que pour le modèle sans graphe (layers=0)")
    if c["inference"]["mode"] not in ("whisper", "isolated", "refine", "knn", "attach"):
        raise ValueError("inference.mode : whisper | isolated | refine | knn | attach")
    if c["model"]["hgnn"]["layers"] < 0:
        raise ValueError("model.hgnn.layers >= 0")
    if c["encoders"]["audio"]["name"] not in ("xlsr", "w2v_bert", "dummy"):
        raise ValueError("encoders.audio.name : xlsr | w2v_bert | dummy")
    if c["encoders"]["text"]["name"] not in ("labse", "bge_m3", "dummy"):
        raise ValueError("encoders.text.name : labse | bge_m3 | dummy")
    if m == "sense_style" and (c["encoders"]["audio"]["name"] != "w2v_bert" or c["encoders"]["text"]["name"] != "bge_m3"):
        log.warning("sense_style est prévu pour w2v_bert + bge_m3 (reçu %s + %s)",
                    c["encoders"]["audio"]["name"], c["encoders"]["text"]["name"])
    return c


def load_config(path, method=None):
    with open(path, encoding="utf-8") as f:
        return resolve(yaml.safe_load(f) or {}, method)


def config_hash(cfg, legacy=False):
    """Hash court de la config SANS seed ni output_root : deux runs identiques partagent le hash.
    legacy=True : hash tel que calculé par les versions où `inference.knn_alpha` (défaut) en faisait partie ;
    run_dir() le teste en second pour réutiliser les dossiers de ces runs sans réentraîner."""
    c = copy.deepcopy(cfg)
    c["run"].pop("seed", None)
    c["run"].pop("output_root", None)
    for k in ("extend_variants", "variants", "infer_variants", "whisper_infer"):   # n'influencent pas l'entraînement
        c.pop(k, None)
    for k in (("use_asr", "attach_alpha") if legacy else ("knn_alpha", "use_asr", "attach_alpha")):
        c.get("inference", {}).pop(k, None)           # clés d'inférence ajoutées après coup : ne changent pas le hash
    if not c.get("train", {}).get("loss", {}).get("h0_weight"):
        c["train"]["loss"].pop("h0_weight", None)      # 0 = comportement historique : même hash qu'avant
    aa = c.get("train", {}).get("aa", {})
    if not aa.get("weight") and not aa.get("sampler"):
        c["train"].pop("aa", None)                     # désactivé : même hash qu'avant l'ajout de la clé
    return hashlib.sha1(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:8]


def dataset_tag(cfg):
    return "+".join(d["name"] for d in cfg["datasets"])


def run_dir(cfg, seed, date=None, create=True):
    date = date or _dt.date.today().isoformat()
    base = Path(cfg["run"]["output_root"]) / dataset_tag(cfg) / cfg["run"]["method"]
    suffix = f"_{config_hash(cfg)}_{cfg['run']['name']}"
    old = sorted(base.glob(f"*{suffix}")) if base.exists() else []
    if not old and base.exists():                        # runs créés avec le hash « legacy » (knn_alpha dans la config)
        old = sorted(base.glob(f"*_{config_hash(cfg, legacy=True)}_{cfg['run']['name']}"))
    # une config identique réutilise son dossier existant (quelle que soit la date) : les seeds s'y accumulent
    name = old[0].name if old else f"{date}{suffix}"
    d = base / name / f"seed{seed}"
    if create:
        d.mkdir(parents=True, exist_ok=True)
        (d / "results").mkdir(exist_ok=True)
        (d / "logs").mkdir(exist_ok=True)
    return d


def cache_root(cfg):
    return Path(cfg["run"]["output_root"]) / "cache"


def save_resolved(cfg, d):
    with open(Path(d) / "config.resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def pick_device(spec):
    import torch
    if spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if spec.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA demandé mais indisponible -> cpu")
        return "cpu"
    return spec


def sha(*parts, n=12):
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:n]
