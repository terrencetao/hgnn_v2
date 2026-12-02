"""experiments.py -- matrice complète d'expériences (toutes les variantes et options), pilotable par SLURM.

  python hgnn_v2/experiments.py list    --config hgnn_v2/configs/bati.yaml
  python hgnn_v2/experiments.py count   --config ...                 # nombre d'expériences (taille du job array)
  python hgnn_v2/experiments.py prep    --config ...                 # extraction, graphes, transcriptions Whisper
  python hgnn_v2/experiments.py run     --config ... --index 3       # une expérience (entraînement + toutes ses inférences)
  python hgnn_v2/experiments.py run     --config ... --name hgnn_default
  python hgnn_v2/experiments.py aggregate --config ...
  python hgnn_v2/experiments.py check   --config ...                 # vérifie les chemins (à lancer avant de soumettre)
Option --smoke : encodeurs factices, 2 époques (test de la matrice sans GPU ni modèles).
Option --extend-csv CSV : ajoute les variantes d'inférence avec extension du graphe de référence.
Clé YAML `extend_variants: {nom: [ {name, csv, columns}, ... ]}` : une variante `refine_<nom>` par entrée (plusieurs datasets possibles).
"""
import argparse
import sys
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "hgnn_v2"

import yaml

from . import asr
from .config import deep_merge, load_config, log, pick_device, resolve
from .data import resolve_path
from .pipeline import prepare, run_all
from .runs import aggregate

W2V_BGE = {"encoders": {"audio": {"name": "w2v_bert", "checkpoint": "facebook/w2v-bert-2.0"},
                        "text": {"name": "bge_m3", "checkpoint": "BAAI/bge-m3"}}}

# --- variantes d'ENTRAÎNEMENT (un modèle chacune) -------------------------------------------------------------
# (nom, méthode, surcharges, jeu d'inférences)  ; jeux : "full" | "whisper_only" | "isolated_only" | "cascade"
TAUS = [0.03, 0.05, 0.1, 0.2]          # grille de tau (0.07 = défaut)
TRAIN_VARIANTS = [
    ("hgnn_default",      "hgnn", {}, "full"),
    ("hgnn_fullgraph",    "hgnn", {"train": {"subgraph": {"enabled": False}}}, "full"),
    ("hgnn_adaptive",     "hgnn", {"train": {"orphan": {"schedule": "adaptive"}}}, "full"),
    ("hgnn_stage2",       "hgnn", {"train": {"orphan": {"stage2": True}}}, "full"),
    ("hgnn_noisolated",   "hgnn", {"train": {"orphan": {"isolated_share": 0.0}}}, "full"),
    ("hgnn_layers1",      "hgnn", {"model": {"hgnn": {"layers": 1}}}, "full"),
    ("hgnn_noa2a",        "hgnn", {"graph": {"audio_to_audio": False}}, "full"),
    ("hgnn_symmetric",    "hgnn", {"train": {"loss": {"symmetric": True}}}, "full"),
    ("hgnn_cosine",       "hgnn", {"train": {"loss": {"name": "cosine"}}}, "full"),
    ("hgnn_hardthr",      "hgnn", {"graph": {"similarity": {"top_k": None}}}, "full"),
    ("hgnn_frac10",       "hgnn", {"train": {"orphan": {"fraction": 0.1}}}, "full"),
    ("hgnn_simple",       "hgnn", {"train": {"mode": "simple"}}, "whisper_only"),
    ("hgnn_w2v_bge",      "hgnn", W2V_BGE, "full"),
    ("hgnn_h0loss",       "hgnn", {"train": {"loss": {"h0_weight": 1.0}}}, "full"),
    ("hgnn_w2v_bge_h0loss", "hgnn", deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}), "full"),
    # types d'arêtes (base w2v-BERT + BGE-M3 + loss h0) : audio seul / texte seul
    ("hgnn_w2v_bge_h0loss_a2a_only", "hgnn", deep_merge(deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}),
                                                       {"graph": {"text_to_audio": False}}), "full"),
    ("hgnn_w2v_bge_h0loss_t2a_only", "hgnn", deep_merge(deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}),
                                                       {"graph": {"audio_to_audio": False}}), "full"),
    ("ablation_nohgnn",   "ablation_nohgnn", {}, "knn_only"),
    ("ablation_nohgnn_w2v_bge", "ablation_nohgnn", W2V_BGE, "knn_only"),
    ("samu_style",        "samu_style", {}, "isolated_only"),
    ("sense_style",       "sense_style", W2V_BGE, "isolated_only"),
    ("cascade_labse",     "cascade", {}, "cascade"),
    ("cascade_bge_m3",    "cascade", {"encoders": {"text": {"name": "bge_m3", "checkpoint": "BAAI/bge-m3"}}}, "cascade"),
    # nombre de voisins du graphe d'ENTRAÎNEMENT (base w2v-BERT + BGE-M3 + loss h0 ; top_k=5 = hgnn_w2v_bge_h0loss).
    # Ajoutées en FIN de liste : les indices des expériences précédentes ne changent pas.
    ("hgnn_w2v_bge_h0loss_topk3",  "hgnn", deep_merge(deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}),
                                                    {"graph": {"similarity": {"top_k": 3}}}), "full"),
    ("hgnn_w2v_bge_h0loss_topk10", "hgnn", deep_merge(deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}),
                                                    {"graph": {"similarity": {"top_k": 10}}}), "full"),
    # --- analyse de sensibilité (base k=5 = hgnn_w2v_bge_h0loss) : lambda de la loss h0 (lambda=0 : hgnn_w2v_bge ; 1 : base)
    # et seuil de similarité delta du graphe d'entraînement (défaut 0.3). Types d'arêtes : *_a2a_only / *_t2a_only ci-dessus.
    ("hgnn_w2v_bge_h0loss_l0.25", "hgnn", deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 0.25}}}), "full"),
    ("hgnn_w2v_bge_h0loss_l0.5",  "hgnn", deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 0.5}}}), "full"),
    ("hgnn_w2v_bge_h0loss_l2",    "hgnn", deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 2.0}}}), "full"),
    ("hgnn_w2v_bge_h0loss_l4",    "hgnn", deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 4.0}}}), "full"),
    ("hgnn_w2v_bge_h0loss_delta0.1", "hgnn", deep_merge(deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}),
                                                       {"graph": {"similarity": {"min_sim": 0.1}}}), "full"),
    ("hgnn_w2v_bge_h0loss_delta0.5", "hgnn", deep_merge(deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}),
                                                       {"graph": {"similarity": {"min_sim": 0.5}}}), "full"),
    # --- grille de la température tau de l'InfoNCE (défaut 0.07), ajoutée en FIN de liste (indices précédents inchangés).
    # Modèle sans graphe (kNN) d'abord, puis modèle HGNN (base = hgnn_w2v_bge_h0loss). tau=0.07 = modèles de base.
    *[(f"ablation_nohgnn_w2v_bge_tau{t}", "ablation_nohgnn", deep_merge(W2V_BGE, {"train": {"loss": {"tau": t}}}), "knn_tau")
      for t in TAUS],
    *[(f"hgnn_w2v_bge_h0loss_tau{t}", "hgnn", deep_merge(deep_merge(W2V_BGE, {"train": {"loss": {"h0_weight": 1.0}}}),
                                                      {"train": {"loss": {"tau": t}}}), "tau_hgnn") for t in TAUS],
    # --- InfoNCE audio<->audio entre audios du même groupe (modèle sans graphe), ajoutée en FIN de liste.
    # `_aa` : terme audio-audio (poids 1) avec lots groupés ; `_aasamp` : MÊMES lots groupés sans le terme (contrôle).
    ("ablation_nohgnn_w2v_bge_aa", "ablation_nohgnn", deep_merge(W2V_BGE, {"train": {"aa": {"weight": 1.0}}}), "knn_only"),
    ("ablation_nohgnn_w2v_bge_aasamp", "ablation_nohgnn", deep_merge(W2V_BGE, {"train": {"aa": {"sampler": True}}}), "knn_only"),
]

# comparaisons qui comptent : 3 seeds par défaut (moyenne ± écart-type) ; les autres variantes restent à 1 seed.
KEY_SEEDS = [0, 1, 2]
KEY_VARIANTS = {"hgnn_default", "hgnn_h0loss", "ablation_nohgnn",                      # xlsr + labse
                "hgnn_w2v_bge", "hgnn_w2v_bge_h0loss", "ablation_nohgnn_w2v_bge",      # w2v-BERT + BGE-M3
                "sense_style",                                                          # topline cosinus
                "hgnn_w2v_bge_h0loss_a2a_only", "hgnn_w2v_bge_h0loss_t2a_only",         # types d'arêtes
                "hgnn_w2v_bge_h0loss_topk3", "hgnn_w2v_bge_h0loss_topk10",              # voisins à l'entraînement
                "hgnn_w2v_bge_h0loss_l0.25", "hgnn_w2v_bge_h0loss_l0.5",                 # lambda de la loss h0
                "hgnn_w2v_bge_h0loss_l2", "hgnn_w2v_bge_h0loss_l4",
                "hgnn_w2v_bge_h0loss_delta0.1", "hgnn_w2v_bge_h0loss_delta0.5"}           # seuil de similarité du graphe
KEY_VARIANTS |= {f"ablation_nohgnn_w2v_bge_tau{t}" for t in TAUS} | {f"hgnn_w2v_bge_h0loss_tau{t}" for t in TAUS}
KEY_VARIANTS |= {"ablation_nohgnn_w2v_bge_aa", "ablation_nohgnn_w2v_bge_aasamp"}

# --- variantes d'INFÉRENCE appliquées au modèle entraîné (results_<tag>/) --------------------------------------
INFER = {
    "isolated":      {"mode": "isolated"},
    "refine_it2":    {"mode": "refine", "n_iter": 2},
    "refine_text":   {"mode": "refine", "use_audio_neighbors": False},
    "refine_k10":    {"mode": "refine", "top_k": 10},
    "refine_k1":     {"mode": "refine", "top_k": 1},
    "refine_k3":     {"mode": "refine", "top_k": 3},
    "refine_k20":    {"mode": "refine", "top_k": 20},
    "refine_sim05":  {"mode": "refine", "min_sim": 0.5},       # voisins plus stricts (défaut 0.3)
    "refine_sim07":  {"mode": "refine", "min_sim": 0.7},
    "knn_a05":       {"mode": "knn", "knn_alpha": 0.5},     # contrôle sans HGNN : moyenne pondérée fixe des textes voisins
    "knn_a0":        {"mode": "knn", "knn_alpha": 0.0},
    "knn_a05_w":     {"mode": "knn", "knn_alpha": 0.5, "use_asr": True},   # kNN + hypothèse Whisper (voisin texte de poids 1)
    "knn_a0_w":      {"mode": "knn", "knn_alpha": 0.0, "use_asr": True},
    "knn_a025":      {"mode": "knn", "knn_alpha": 0.25},    # grille de α (sélection sur valid) : 0, 0.25, 0.5, 0.75 (1 = isolated)
    "knn_a075":      {"mode": "knn", "knn_alpha": 0.75},
    "knn_a025_w":    {"mode": "knn", "knn_alpha": 0.25, "use_asr": True},
    "knn_a075_w":    {"mode": "knn", "knn_alpha": 0.75, "use_asr": True},
    "attach":        {"mode": "attach"},                    # requête insérée dans le graphe, reliée aux textes de ses voisins audio
    "attach_w":      {"mode": "attach", "use_asr": True},
    "whisper":       {"mode": "whisper"},
}
# --- grille k / delta du kNN (modèle sans graphe) : un paramètre à la fois autour du défaut k=5, delta=0.3
# trois familles : audio seul alpha=0.5, +Whisper alpha=0.5, +Whisper alpha=0
KNN_FAMILIES = {"a05": {"knn_alpha": 0.5}, "a05_w": {"knn_alpha": 0.5, "use_asr": True}, "a0_w": {"knn_alpha": 0.0, "use_asr": True}}
KNN_GRID = {}
for _f, _o in KNN_FAMILIES.items():
    for _k in (1, 3, 10, 20):
        KNN_GRID[f"knn_{_f}_k{_k}"] = {"mode": "knn", "top_k": _k, **_o}
    for _d in (0.0, 0.1, 0.5, 0.7):
        KNN_GRID[f"knn_{_f}_d{_d}"] = {"mode": "knn", "min_sim": _d, **_o}
# --- contrôles demandés par la revue : k = 0 (hypothèse Whisper seule mélangée à h, aucune mémoire : q' = norm(a*h + (1-a)*t_hyp))
# et plus proche voisin seul (k = 1, alpha = 0, sans Whisper : on renvoie le texte du voisin audio le plus proche)
KNN_GRID["knn_a05_w_k0"] = {"mode": "knn", "top_k": 0, "knn_alpha": 0.5, "use_asr": True}
KNN_GRID["knn_a0_k1"] = {"mode": "knn", "top_k": 1, "knn_alpha": 0.0}
# balayage de alpha à k = 0 (hypothèse Whisper + h, aucune mémoire) : alpha = 1 est "isolated", 0.5 est knn_a05_w_k0
for _nm, _al in (("a0", 0.0), ("a01", 0.1), ("a025", 0.25), ("a04", 0.4), ("a06", 0.6), ("a075", 0.75), ("a09", 0.9)):
    KNN_GRID[f"knn_{_nm}_w_k0"] = {"mode": "knn", "top_k": 0, "knn_alpha": _al, "use_asr": True}
# --- diagnostic ORACLE (hypothèse d'induction) : mêmes voisins "idéaux" (texte le plus proche du texte gold, phrase
# identique exclue) donnés à l'agrégation fixe (kNN) et à l'agrégation HGNN (attach) ; oracle_frac = part de voisins oracle.
ORACLE = {}
for _fr, _sfx in ((1.0, "or"), (0.5, "or50")):
    ORACLE[f"knn_a05_{_sfx}"] = {"mode": "knn", "knn_alpha": 0.5, "neighbors": "oracle", "oracle_frac": _fr}
    ORACLE[f"knn_a0_{_sfx}"] = {"mode": "knn", "knn_alpha": 0.0, "neighbors": "oracle", "oracle_frac": _fr}
ORACLE_HGNN = {f"attach_{_sfx}": {"mode": "attach", "neighbors": "oracle", "oracle_frac": _fr}
               for _fr, _sfx in ((1.0, "or"), (0.5, "or50"))}
ORACLE_MODEL = "hgnn_w2v_bge_h0loss"          # modèle HGNN de référence pour la comparaison d'agrégateurs
INFER.update(KNN_GRID)
INFER.update(ORACLE)
INFER.update(ORACLE_HGNN)
SETS = {"full": ["isolated", "refine_it2", "refine_text", "refine_k10", "refine_k1", "refine_k3", "refine_k20",
                 "refine_sim05", "refine_sim07", "knn_a05", "knn_a0", "knn_a05_w", "knn_a0_w", "attach", "attach_w",
                 "whisper"],
        "knn_only": ["isolated", "knn_a0", "knn_a025", "knn_a05", "knn_a075", "knn_a0_w", "knn_a025_w", "knn_a05_w", "knn_a075_w"],   # modèle sans graphe : kNN sur h0 seulement
        "knn_tau": ["isolated", "knn_a0", "knn_a05", "knn_a0_w", "knn_a05_w"],                 # grille de tau : jeu réduit
        "tau_hgnn": ["isolated", "knn_a05", "knn_a05_w", "whisper", "attach"],                 # grille de tau (HGNN) : jeu réduit
        "whisper_only": [], "isolated_only": [], "cascade": []}
MAIN_INFER = {"full": "refine", "knn_only": "isolated", "knn_tau": "isolated", "tau_hgnn": "refine", "whisper_only": "whisper", "isolated_only": "isolated", "cascade": "whisper"}


def make_cfg(base, over, method, name, smoke, seeds):
    c = deep_merge(base, over)
    c["run"]["name"], c["run"]["method"] = name, method
    if seeds:
        c["run"]["seed"] = seeds
    if smoke:
        c = deep_merge(c, {"encoders": {"audio": {"name": "dummy"}, "text": {"name": "dummy"}, "num_workers": 0,
                                        "min_duration_s": 0.1},
                           "train": {"epochs": 2, "batch_size": 16, "patience": 0},
                           "inference": {"whisper": {"model": "oracle_noisy"}}})
    return resolve(c, method)


NEED_WHISPER = {"hgnn_simple", "hgnn_stage2", "cascade_labse", "cascade_bge_m3"}     # inutiles si Whisper est désactivé


def whisper_enabled(base_cfg):
    if base_cfg.get("whisper_infer"):      # active les variantes Whisper sans changer le hash des runs existants
        return True
    return (((base_cfg.get("inference") or {}).get("whisper") or {}).get("enabled", True))


def experiments(base_cfg, smoke=False, seeds=None, extend_csv=None):
    out = []
    wh = whisper_enabled(base_cfg)
    only, only_inf = base_cfg.get("variants"), base_cfg.get("infer_variants")     # restrictions optionnelles du YAML
    for name, method, over, iset in TRAIN_VARIANTS:
        if (not wh and name in NEED_WHISPER) or (only and name not in only):
            continue
        inf = {"mode": MAIN_INFER[iset]}
        sd = seeds or (KEY_SEEDS if name in KEY_VARIANTS else None)
        cfg = make_cfg(deep_merge(base_cfg, {"inference": inf}), over, method, name, smoke, sd)
        extra = []
        if iset == "knn_only" and name == "ablation_nohgnn_w2v_bge":
            extra = list(KNN_GRID) + list(ORACLE)
        elif name == ORACLE_MODEL:
            extra = list(ORACLE) + list(ORACLE_HGNN)
        variants = {t: INFER[t] for t in SETS[iset] + extra
                    if (wh or not (t == "whisper" or INFER[t].get("use_asr"))) and (not only_inf or t in only_inf)}
        if iset in ("full", "knn_only"):          # extensions déclarées dans le YAML : clé `extend_variants`
            for k, ent in (base_cfg.get("extend_variants") or {}).items():
                if iset == "knn_only":               # sans HGNN : seul le kNN existe
                    for tag, al in (("0", 0.0), ("25", 0.25), ("", 0.5), ("75", 0.75)):     # grille de α avec extension
                        nm = "knn0" if tag == "0" else (f"knn{tag}" if tag else "knn")
                        variants[f"{nm}_{k}"] = {"mode": "knn", "knn_alpha": al, "extend": ent}
                        if wh:
                            variants[f"{nm.replace('knn', 'knnw', 1)}_{k}"] = {"mode": "knn", "knn_alpha": al, "use_asr": True, "extend": ent}
                    continue
                variants[f"refine_{k}"] = {"mode": "refine", "extend": ent}
                for kk in (10, 20):                  # extension avec plus de voisins
                    variants[f"refine_{k}_k{kk}"] = {"mode": "refine", "top_k": kk, "extend": ent}
                if wh:                               # hypothèse Whisper + graphe étendu
                    variants[f"whisper_{k}"] = {"mode": "whisper", "extend": ent}
                variants[f"knn_{k}"] = {"mode": "knn", "knn_alpha": 0.5, "extend": ent}
                variants[f"knn0_{k}"] = {"mode": "knn", "knn_alpha": 0.0, "extend": ent}
                variants[f"attach_{k}"] = {"mode": "attach", "extend": ent}
                if wh:
                    variants[f"knnw_{k}"] = {"mode": "knn", "knn_alpha": 0.5, "use_asr": True, "extend": ent}
                    variants[f"attachw_{k}"] = {"mode": "attach", "use_asr": True, "extend": ent}
        if extend_csv and iset == "full":
            ext = [{"name": "ext", "csv": extend_csv, "columns": base_cfg["datasets"][0].get("columns")}]
            variants["refine_ext"] = {"mode": "refine", "extend": ext}
            if wh:
                variants["whisper_ext"] = {"mode": "whisper", "extend": ext}
        out.append((name, cfg, variants))
    return out


def run_experiment(name, cfg, variants, skip_done=True):
    """Entraînement puis variantes d'inférence. Un échec d'une variante n'empêche pas les suivantes ;
    l'expérience se termine en erreur (code != 0) à la fin si au moins une étape a échoué."""
    from .config import run_dir
    failures = []
    for seed in cfg["run"]["seed"]:
        rdir = None
        try:
            rdir = run_dir(cfg, seed, create=False)
            if skip_done and (rdir / "results" / "summary.json").exists():
                log.info("[%s] déjà terminé (seed %d) : entraînement et inférence principale ignorés", name, seed)
            else:
                rdir, _ = run_all(cfg, seed, ("train", "infer", "evaluate") if cfg["run"]["method"] != "cascade"
                                  else ("infer", "evaluate"))
        except Exception:
            log.error("[%s] seed %s : ÉCHEC entraînement/inférence principale\n%s", name, seed, traceback.format_exc())
            failures.append((seed, "principal"))
            continue                       # sans modèle, les variantes n'ont pas de sens
        for tag, ov in variants.items():
            try:
                if skip_done and (rdir / f"results_{tag}" / "summary.json").exists():
                    continue
                run_all(deep_merge(cfg, {"inference": ov}), seed, ("evaluate",), rdir=rdir, tag=tag)
            except Exception:
                log.error("[%s] seed %s variante %s : ÉCHEC\n%s", name, seed, tag, traceback.format_exc())
                failures.append((seed, tag))
    if failures:
        raise SystemExit(f"[{name}] étapes en échec : {failures}")


def prep(base_cfg, smoke, seeds):
    """Extraction audio + texte, graphes et transcriptions Whisper pour les deux jeux d'encodeurs."""
    wh = whisper_enabled(base_cfg)
    exps = experiments(base_cfg, smoke, seeds)
    need_xlsr = any(c["encoders"]["audio"]["name"] == "xlsr" for _, c, _ in exps)
    need_w2v = any(c["encoders"]["audio"]["name"] == "w2v_bert" for _, c, _ in exps)
    need_bge = any(c["run"]["method"] == "cascade" for _, c, _ in exps)
    for label, over in (("xlsr+labse", {}), ("w2v_bert+bge_m3", W2V_BGE)):
        if base_cfg.get("variants") and not (need_xlsr if label == "xlsr+labse" else need_w2v):
            continue                                  # YAML restreint à certaines variantes : inutile de tout préparer
        cfg = make_cfg(base_cfg, over, "hgnn", f"prep_{label}", smoke, seeds)
        log.info("=== prep %s ===", label)
        ctx = prepare(cfg, need_graph=True)
        dev = pick_device(cfg["run"]["device"]["infer"])
        for s, df in ctx.data.items():
            if wh:
                asr.transcribe(df, cfg, dev)    # cache partagé : évite les calculs concurrents entre jobs
    # encodeurs texte seuls pour les cascades bge
    if base_cfg.get("variants") and not need_bge:
        return
    cfg = make_cfg(base_cfg, {"encoders": {"text": {"name": "bge_m3", "checkpoint": "BAAI/bge-m3"}}},
                   "cascade", "prep_bge", smoke, seeds)
    prepare(cfg, need_graph=False)


def check(base_cfg):
    """Vérifie les chemins avant de soumettre : CSV présents (ou candidats), nombre de lignes, échantillon d'audios."""
    import csv
    ok = True

    def one(label, spec, ds):
        nonlocal ok
        path = resolve_path(spec)
        if path is None or not Path(path).exists():
            print(f"  {label:34s} MANQUANT  ({spec})")
            ok = ok and label.split("/")[-1] == "valid"          # un valid absent n'est pas bloquant
            return
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter=ds.get("sep", ",")))
        col = (ds.get("columns") or {}).get("audio", "audio_path")
        root = ds.get("audio_root")
        miss = 0
        sample = rows[:20]
        for r in sample:
            p = Path(root) / r[col] if root else Path(r[col])
            miss += not p.exists()
        flag = "" if not miss else f"  !! {miss}/{len(sample)} audios introuvables"
        ok = ok and not miss
        print(f"  {label:34s} {len(rows):7d} lignes  {path}{flag}")
    for ds in base_cfg["datasets"]:
        print(f"[{ds['name']}]")
        for sp in ("train", "valid", "test"):
            if ds.get(sp):
                one(f"{ds['name']}/{sp}", ds[sp], ds)
    for k, ent in (base_cfg.get("extend_variants") or {}).items():
        for e in ent:
            print(f"[extension {k}]")
            one(f"{e['name']}/csv", e.get("csv", e.get("train")), e)
    print("=> tout est en ordre" if ok else "=> corrigez les chemins ci-dessus avant de soumettre")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["list", "count", "prep", "run", "aggregate", "check"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--extend-csv", default=None)
    ap.add_argument("--no-skip", action="store_true", help="ne pas ignorer les expériences déjà terminées")
    a = ap.parse_args(argv)
    base = yaml.safe_load(open(a.config, encoding="utf-8"))
    base_cfg = deep_merge({}, base)
    if a.step == "check":
        sys.exit(0 if check(base_cfg) else 1)
    if a.step == "aggregate":
        for r in aggregate(load_config(a.config)["run"]["output_root"]):
            log.info("%s", r)
        return
    if a.step == "prep":
        prep(base_cfg, a.smoke, a.seeds)
        return
    exps = experiments(base_cfg, a.smoke, a.seeds, a.extend_csv)
    if a.step == "count":
        print(len(exps))
    elif a.step == "list":
        for i, (n, c, v) in enumerate(exps):
            print(f"{i:2d}  {n:26s} méthode={c['run']['method']:16s} inférences: principale({c['inference']['mode']}) + {list(v)}")
    else:
        if a.index is not None and a.index >= len(exps):
            log.info("index %d hors plage (%d expériences avec cette config) : rien à faire", a.index, len(exps))
            return
        sel = [e for i, e in enumerate(exps) if i == a.index or e[0] == a.name]
        if not sel:
            ap.error("--index ou --name invalide (voir `list`)")
        for n, c, v in sel:
            run_experiment(n, c, v, skip_done=not a.no_skip)


if __name__ == "__main__":
    main()
