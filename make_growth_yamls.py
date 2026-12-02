"""Génère les YAML « extension contre réentraînement » : entraîne sur une fraction f des phrases du train, puis étend le
graphe de référence avec le complément (sans réentraîner) ; à comparer au modèle entraîné sur 100 % (config d'origine).
  python hgnn_v2/make_growth_yamls.py hgnn_v2/configs/bati.yaml hgnn_v2/configs/oromo.yaml --fractions 25 50 75
Crée configs/<dataset>_f<pct>.yaml (dataset nommé <dataset>_f<pct> : dossier runs/ et colonnes d'agrégation séparés)."""
import argparse
import copy
from pathlib import Path

import yaml

VARIANTS = ["hgnn_w2v_bge_h0loss", "ablation_nohgnn_w2v_bge"]     # 3 seeds chacune (KEY_VARIANTS)
INFER = ["isolated", "refine_k10", "knn_a05", "knn_a0", "knn_a025", "knn_a075", "attach"]
INFER_W = ["knn_a05_w", "knn_a05_w_k0", "knn_a0_w", "knn_a025_w", "knn_a075_w", "attach_w"]            # variantes avec hypothèse Whisper (si --whisper)


MODEL = "hgnn_w2v_bge_h0loss"


def make(base, pct, seed=0, whisper=False, model=MODEL, late=False):
    c = copy.deepcopy(base)
    ds = c["datasets"][0]
    name = f"{ds['name']}_f{pct}"
    rest = {k: ds[k] for k in ("sep", "columns", "audio_root") if k in ds}
    rest.update({"name": f"{ds['name']}_rest{pct}", "train": ds["train"], "train_fraction": pct / 100,
                 "train_seed": seed, "train_part": "rest"})
    ds.update({"name": name, "train_fraction": pct / 100, "train_seed": seed})
    c["run"]["name"] = f"{name}_w2v_bge"
    inf = c.setdefault("inference", {})
    inf.setdefault("mode", "refine")
    if late:                         # Whisper ajouté après coup : inference.whisper.enabled reste false (même hash, pas de réentraînement)
        whisper = True
        inf["whisper"] = {"enabled": False}
        c["whisper_infer"] = True
    elif whisper:                    # garde la config Whisper du dataset (langue) : variantes whisper et whisper_<ext>
        inf["whisper"] = {**(inf.get("whisper") or {}), "enabled": True}
    else:
        inf["whisper"] = {"enabled": False}
    c["variants"] = [model, "ablation_nohgnn_w2v_bge"]
    c["infer_variants"] = INFER + (["whisper"] + INFER_W if whisper else [])
    c["extend_variants"] = {f"rest{pct}": [rest]}
    return name, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--fractions", type=int, nargs="+", default=[25, 50, 75])
    ap.add_argument("--seed", type=int, default=0, help="tirage des phrases conservées")
    ap.add_argument("--model", default=MODEL, help="variante HGNN entraînée (défaut : k=5 ; hgnn_w2v_bge_h0loss_topk3 = k=3)")
    ap.add_argument("--whisper-late", action="store_true", help="comme --whisper pour des runs déjà entraînés sans Whisper : le hash ne change pas")
    ap.add_argument("--whisper", action="store_true", help="active l'inférence Whisper (+ extension avec Whisper)")
    a = ap.parse_args()
    for path in a.configs:
        base = yaml.safe_load(open(path, encoding="utf-8"))
        for pct in a.fractions:
            name, c = make(base, pct, a.seed, a.whisper, a.model, a.whisper_late)
            out = Path(path).parent / f"{name}.yaml"
            out.write_text(f"# {name} : entraînement sur {pct} % des phrases ; extension `refine_rest{pct}` = les {100 - pct} % restants "
                           f"ajoutés au graphe à l'inférence (sans réentraîner).\n"
                           + yaml.safe_dump(c, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(out)


if __name__ == "__main__":
    main()
