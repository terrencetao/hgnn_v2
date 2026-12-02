"""cli.py -- python -m hgnn_v2.cli {extract,graph,train,infer,evaluate,all,aggregate} --config c.yaml [--method m]"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):        # lancé comme `python hgnn_v2/cli.py` : on rend le package importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "hgnn_v2"

from .config import load_config, log, run_dir
from .pipeline import prepare, run_all
from .runs import aggregate


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hgnn_v2")
    ap.add_argument("step", choices=["extract", "graph", "train", "infer", "evaluate", "all", "aggregate"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default=None, help="hgnn | ablation_nohgnn | samu_style | sense_style | cascade")
    ap.add_argument("--seed", type=int, nargs="*", default=None)
    ap.add_argument("--run-dir", default=None, help="dossier d'un run existant (…/seed0) à ré-inférer")
    ap.add_argument("--tag", default=None, help="résultats dans results_<tag>/ (avec --run-dir)")
    ap.add_argument("--date", default=None, help="date du dossier d'exécution (infer/evaluate sur un run existant)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.method)
    if a.step == "aggregate":
        for r in aggregate(cfg["run"]["output_root"]):
            log.info("%s", r)
        return
    if a.step == "extract":
        prepare(cfg, need_graph=False)
        return
    if a.step == "graph":
        prepare(cfg, need_graph=True)
        return
    steps = {"train": ("train",), "infer": ("infer",), "evaluate": ("evaluate",),
             "all": ("train", "infer", "evaluate")}[a.step]
    if a.step == "train":
        steps = ("train",)
    rdir0 = None
    if a.run_dir:        # ré-inférence : config d'entraînement du run + sections inference/evaluation du YAML courant
        import yaml
        from .config import deep_merge
        rdir0 = a.run_dir
        trained = yaml.safe_load(open(Path(rdir0) / "config.resolved.yaml", encoding="utf-8"))
        trained = deep_merge(trained, {"inference": cfg["inference"], "evaluation": cfg["evaluation"]})
        cfg = trained
        if not a.tag:
            ap.error("--run-dir demande --tag (nom du dossier results_<tag>)")
    for seed in (a.seed if a.seed else cfg["run"]["seed"]):
        rdir, summary = run_all(cfg, seed, steps, a.date, rdir0, a.tag)
        log.info("Exécution terminée : %s", rdir)


if __name__ == "__main__":
    main()
