"""Tests CPU sur données synthétiques : python -m pytest hgnn_v2/tests -q (depuis le dossier parent)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from make_synth import make  # noqa: E402

from hgnn_v2.config import resolve  # noqa: E402
from hgnn_v2.losses import infonce  # noqa: E402
from hgnn_v2.orphans import Sampler, make_blocks  # noqa: E402
from hgnn_v2.pipeline import build_model, prepare  # noqa: E402


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    p = make(root / "data")
    cfg = resolve({"run": {"output_root": str(root / "runs")},
                   "datasets": [{"name": "s", **p}],
                   "encoders": {"audio": {"name": "dummy"}, "text": {"name": "dummy"}, "min_duration_s": 0.1,
                                "num_workers": 0},
                   "model": {"hgnn": {"layers": 2, "dropout": 0.0}}})
    return prepare(cfg)


def test_orphan_masking_no_leak(ctx):
    g = ctx.graph
    rng = np.random.default_rng(0)
    sm = Sampler(g, ctx.cfg, rng)
    for blk in make_blocks(g.G, 0.3, rng):
        orph = np.zeros(g.G, bool)
        orph[blk] = True
        for a in np.where(orph[g.audio_group])[0][:20]:
            s = sm.sources(a, orph)
            own_texts = [g.text_vec[t] for t in g.g_texts(g.audio_group[a])]
            for v in s.t_vec:                      # aucun texte d'un groupe orphelin
                assert not any(np.array_equal(v, o) for o in own_texts)
                assert not any(np.array_equal(v, g.text_vec[t]) for og in blk for t in g.g_texts(og))
            for b in s.a_ids:                      # aucun audio d'un groupe orphelin (frères inclus)
                assert not orph[g.audio_group[b]]


def test_non_orphan_keeps_group_edges(ctx):
    g = ctx.graph
    sm = Sampler(g, ctx.cfg, np.random.default_rng(0))
    orph = np.zeros(g.G, bool)
    orph[:5] = True
    a = int(np.where(~orph[g.audio_group])[0][0])
    s = sm.sources(a, orph)
    gt = g.text_vec[g.g_texts(g.audio_group[a])]
    assert any(np.array_equal(v, gt[0]) for v in s.t_vec)
    assert any(w == 1.0 for w in s.t_w)


def test_isolated_has_no_sources(ctx):
    sm = Sampler(ctx.graph, ctx.cfg, np.random.default_rng(0))
    assert len(sm.sources(0, np.zeros(ctx.graph.G, bool), isolated=True)) == 0


def test_layers0_is_h0(ctx):
    cfg = copy.deepcopy(ctx.cfg)
    cfg["model"]["hgnn"]["layers"] = 0
    m = build_model(cfg, ctx.stores["train"].dim, ctx.tenc.dim).eval()
    top, _ = m.encode_nodes([0, 1, 2], lambda n, h: None, ctx.stores["train"], "cpu")
    assert torch.allclose(top, m.h0_nodes([0, 1, 2], ctx.stores["train"], "cpu"), atol=1e-6)


def test_query_propagation_matches_node_encoding(ctx):
    """Une requête virtuelle avec les mêmes sources qu'un nœud réel doit donner la même représentation."""
    g, store = ctx.graph, ctx.stores["train"]
    m = build_model(ctx.cfg, store.dim, ctx.tenc.dim).eval()
    sm = Sampler(g, ctx.cfg, np.random.default_rng(0))
    sm.cap = 0                                    # pas de sous-échantillonnage : sources déterministes
    orph = np.zeros(g.G, bool)
    orph[g.audio_group[0]] = True
    fn = lambda n, h: sm.sources(n, orph if h == 0 else np.zeros(g.G, bool), fanout=None)
    with torch.no_grad():
        top, _ = m.encode_nodes([0], fn, store, "cpu", detach_hop2=False)
        s0 = fn(0, 0)
        ref_fn = lambda n, h: sm.sources(n, orph, fanout=None)
        ids = sorted(set(s0.a_ids))
        _, levels = m.encode_nodes(ids, lambda n, h: sm.sources(n, orph, fanout=None), store, "cpu",
                                   depth=m.L - 1, detach_hop2=False)
        # les états de référence doivent être calculés avec le même masque que dans encode_nodes (hop >= 1)
        h0 = m.h0_nodes([0], store, "cpu")
        q = m.propagate_query(h0, [s0], levels, "cpu")
    # même masque pour les voisins : en encode_nodes les voisins (hop 1) utilisent `zeros` ; on recalcule à l'identique
    with torch.no_grad():
        _, levels2 = m.encode_nodes(ids, lambda n, h: sm.sources(n, np.zeros(g.G, bool), fanout=None), store, "cpu",
                                    depth=m.L - 1, detach_hop2=False)
        q2 = m.propagate_query(h0, [s0], levels2, "cpu")
    assert top.shape == q2.shape
    assert torch.allclose(top, q2, atol=1e-5), float((top - q2).abs().max())


def test_infonce_masks_false_negatives():
    h = torch.randn(4, 8)
    t = h.clone()
    gids = torch.tensor([0, 0, 1, 2])
    a = infonce(h, t, gids, 0.1, mask_false_neg=True)
    b = infonce(h, t, gids, 0.1, mask_false_neg=False)
    assert a.item() <= b.item() + 1e-6


def test_h0_loss_gradient_reaches_projection():
    """La loss sur h0 donne un gradient direct au pooling/projection (l'InfoNCE du HGNN ne passe que par les couches)."""
    import torch
    from hgnn_v2.losses import infonce
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 8)
    x, t = torch.randn(6, 4), torch.randn(6, 8)
    h0 = lin(x)
    infonce(h0, t, torch.arange(6), 0.07).backward()
    assert lin.weight.grad.abs().sum() > 0


def _fake_transformers(monkeypatch, behaviour):
    import sys
    import types
    m = types.ModuleType("transformers")
    m.pipeline = lambda *a, **k: behaviour
    monkeypatch.setitem(sys.modules, "transformers", m)


def _asr_cfg(tmp_path):
    return {"inference": {"whisper": {"model": "fake", "language": None, "cache": True, "batch_size": 3}},
            "encoders": {"sampling_rate": 100}, "run": {"output_root": str(tmp_path)}}


def test_asr_truncation_fallback_and_resume(monkeypatch, tmp_path):
    """Audios tronqués à 30 s ; un batch refusé (clés différentes) retombe sur un audio à la fois ; reprise après plantage."""
    import numpy as np
    import pandas as pd
    from hgnn_v2 import asr, features
    monkeypatch.setattr(features, "load_wave", lambda p, sr: np.zeros(100 * 45, dtype="float32"))
    seen = []

    def pipe(inp, **kw):
        if isinstance(inp, list):
            raise ValueError("The elements of the batch contain different keys")
        seen.append(len(inp["raw"]))
        return {"text": " ok "}
    _fake_transformers(monkeypatch, pipe)
    df = pd.DataFrame({"audio_path": [f"a{i}.wav" for i in range(7)]})
    h = asr.transcribe(df, _asr_cfg(tmp_path), "cpu")
    assert h == ["ok"] * 7 and max(seen) == 3000            # 30 s à 100 Hz
    # plantage au 2e batch, puis reprise
    calls = {"n": 0}

    def crashing(inp, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("panne")
        return [{"text": "x"} for _ in inp]
    _fake_transformers(monkeypatch, crashing)
    df2 = pd.DataFrame({"audio_path": [f"b{i}.wav" for i in range(7)]})
    import pytest
    with pytest.raises(RuntimeError):
        asr.transcribe(df2, _asr_cfg(tmp_path), "cpu")
    got = []
    _fake_transformers(monkeypatch, lambda inp, **kw: got.append(len(inp)) or [{"text": "y"} for _ in inp])
    h2 = asr.transcribe(df2, _asr_cfg(tmp_path), "cpu")
    assert len(h2) == 7 and h2[:3] == ["x"] * 3 and sum(got) == 4      # seuls les 4 restants sont retraités


def test_whisper_disabled_filters_experiments():
    from hgnn_v2 import experiments as E
    base = {"run": {}, "datasets": [{"name": "d", "train": "t.csv", "columns": {}}]}
    on = [n for n, _, _ in E.experiments(base)]
    off = [n for n, _, _ in E.experiments({**base, "inference": {"whisper": {"enabled": False}}})]
    assert set(on) - set(off) == E.NEED_WHISPER and len(off) == len(on) - 4


def test_resolve_path_candidates(tmp_path):
    from hgnn_v2.data import resolve_path
    a = tmp_path / "b.csv"
    a.write_text("x")
    assert resolve_path([str(tmp_path / "a.csv"), str(a)]) == str(a)
    assert resolve_path([str(tmp_path / "a.csv")]) is None
    assert resolve_path("tel_quel.csv") == "tel_quel.csv"


def test_train_fraction_partition(tmp_path):
    """head et rest sont disjoints par phrase, complémentaires, stables, et indépendants du nom du dataset."""
    import pandas as pd
    from hgnn_v2.data import load_split
    rows = [{"audio_path": f"a{i}.wav", "transcription": f"phrase {i % 400}", "duration": 3.0} for i in range(1000)]
    csv = tmp_path / "t.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    base = {"train": str(csv), "columns": {"audio": "audio_path", "text": "transcription", "duration": "duration"}}
    full = load_split({"name": "x", **base}, "train")
    head = load_split({"name": "x", "train_fraction": 0.25, **base}, "train")
    rest = load_split({"name": "autre_nom", "train_fraction": 0.25, "train_part": "rest", **base}, "train")
    assert len(head) + len(rest) == len(full)
    assert not set(head["text"]) & set(rest["text"])
    assert set(head["text"]) | set(rest["text"]) == set(full["text"])
    assert 0.15 < len(head) / len(full) < 0.35
    head2 = load_split({"name": "x", "train_fraction": 0.25, **base}, "train")
    assert list(head["audio_path"]) == list(head2["audio_path"])
    assert len(load_split({"name": "x", "train_fraction": 0.25, **base}, "valid", key="train")) == len(full)   # seul le train est concerné


def test_knn_control(ctx):
    from hgnn_v2.infer import query_vectors
    cfg = copy.deepcopy(ctx.cfg)
    cfg["inference"]["mode"] = "knn"
    df, store = ctx.data["valid"], ctx.stores["valid"]
    m = build_model(cfg, ctx.stores["train"].dim, ctx.tenc.dim).eval()
    res = {}
    for a in (1.0, 0.0):
        cfg["inference"]["knn_alpha"] = a
        res[a] = query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc)
    h0 = torch.nn.functional.normalize(m.h0_nodes(list(range(len(df))), store, "cpu"), dim=-1).detach().numpy()
    assert np.allclose(res[1.0], h0, atol=1e-5)
    assert np.allclose(np.linalg.norm(res[0.0], axis=1), 1, atol=1e-4)
    assert not np.allclose(res[0.0], h0)


def test_attach_and_asr(ctx):
    from hgnn_v2.infer import query_vectors
    cfg = copy.deepcopy(ctx.cfg)
    df, store = ctx.data["valid"], ctx.stores["valid"]
    m = build_model(cfg, ctx.stores["train"].dim, ctx.tenc.dim).eval()
    hyps = ["texte"] * len(df)
    res = {}
    for name, mode, asr in (("attach", "attach", False), ("attach_w", "attach", True),
                            ("knn", "knn", False), ("knn_w", "knn", True)):
        cfg["inference"].update({"mode": mode, "use_asr": asr, "knn_alpha": 0.5})
        res[name] = query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc, hyps=hyps)
        assert res[name].shape[0] == len(df) and np.isfinite(res[name]).all()
    assert not np.allclose(res["attach"], res["attach_w"])      # l'hypothèse Whisper change le résultat
    assert not np.allclose(res["knn"], res["knn_w"])
    assert not np.allclose(res["attach"], res["knn"])           # le GNN propage : différent de la moyenne fixe
    cfg["inference"]["use_asr"] = True
    cfg["inference"]["mode"] = "attach"
    try:
        query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc, hyps=None)
        raise AssertionError("hyps manquantes aurait dû lever")
    except ValueError:
        pass


def test_knn_without_hgnn(ctx):
    """kNN accepté pour un modèle sans graphe (layers=0) ; attach/refine retombent sur isolated."""
    from hgnn_v2.infer import query_vectors
    cfg = copy.deepcopy(ctx.cfg)
    cfg["model"]["hgnn"]["layers"] = 0
    df, store = ctx.data["valid"], ctx.stores["valid"]
    m = build_model(cfg, ctx.stores["train"].dim, ctx.tenc.dim).eval()
    assert m.L == 0
    iso = query_vectors(m, None, None, store, df, {**cfg, "inference": {**cfg["inference"], "mode": "isolated"}},
                        "cpu", ctx.tenc)
    for asr_on in (False, True):
        cfg["inference"].update({"mode": "knn", "use_asr": asr_on, "knn_alpha": 0.5})
        v = query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc,
                          hyps=["texte"] * len(df) if asr_on else None)
        assert v.shape == iso.shape and np.isfinite(v).all() and not np.allclose(v, iso)
    cfg["inference"].update({"mode": "attach", "use_asr": False})
    assert np.allclose(query_vectors(m, None, None, store, df, cfg, "cpu", ctx.tenc), iso)


def test_oracle_neighbors(ctx):
    """Diagnostic oracle : voisins choisis par le texte gold, phrase identique exclue (pas de fuite) ; poids = cosinus audio."""
    from hgnn_v2.infer import _audio_neighbors, query_vectors
    cfg = copy.deepcopy(ctx.cfg)
    df, store = ctx.data["valid"], ctx.stores["valid"]
    m = build_model(cfg, ctx.stores["train"].dim, ctx.tenc.dim).eval()
    h0 = m.h0_nodes(list(range(len(df))), store, "cpu")
    qt = ctx.tenc.encode(df["text"].tolist())
    base = _audio_neighbors(m, ctx.graph, ctx.stores["train"], h0, df, cfg, "cpu", None, False)
    cfg["inference"].update({"neighbors": "oracle", "oracle_frac": 1.0})
    _, picks, ws = _audio_neighbors(m, ctx.graph, ctx.stores["train"], h0, df, cfg, "cpu", None, False, qt)
    tv = ctx.graph.text_vec[ctx.graph.audio_text]
    for i, p in enumerate(picks):
        assert 1 <= len(p) <= cfg["inference"]["top_k"] and len(ws[i]) == len(p)
        sims = tv[p] @ (qt[i] / np.linalg.norm(qt[i])) / np.linalg.norm(tv[p], axis=1)
        assert (sims < 0.999).all()                              # la phrase identique n'est jamais voisine
    assert picks != base[1]                                      # la sélection change réellement
    cfg["inference"].update({"mode": "knn", "knn_alpha": 0.5})
    v = query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc)
    assert v.shape[0] == len(df) and np.isfinite(v).all()
    cfg["inference"].update({"mode": "attach", "oracle_frac": 0.5})
    v = query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc)
    assert np.isfinite(v).all()
    cfg["inference"].pop("neighbors")
    cfg["inference"]["mode"] = "knn"
    try:
        _audio_neighbors(m, ctx.graph, ctx.stores["train"], h0, df, {**cfg, "inference": {**cfg["inference"], "neighbors": "oracle"}}, "cpu", None, False)
        raise AssertionError("qtext manquant aurait dû lever")
    except ValueError:
        pass


def test_tau_and_knn_grid_experiments():
    from hgnn_v2 import experiments as E
    base = {"run": {"name": "x", "method": "hgnn", "seed": [0], "output_root": "r", "device": {}},
            "datasets": [{"name": "d", "train": "t.csv"}]}
    base = E.deep_merge(__import__("hgnn_v2.config", fromlist=["DEFAULTS"]).DEFAULTS if hasattr(__import__("hgnn_v2.config", fromlist=["x"]), "DEFAULTS") else {}, base)
    exps = {n: (c, v) for n, c, v in E.experiments(base)}
    for t in E.TAUS:
        assert exps[f"ablation_nohgnn_w2v_bge_tau{t}"][0]["train"]["loss"]["tau"] == t
        assert exps[f"hgnn_w2v_bge_h0loss_tau{t}"][0]["train"]["loss"]["h0_weight"] == 1.0
    ng = exps["ablation_nohgnn_w2v_bge"][1]
    assert "knn_a05_k20" in ng and "knn_a0_w_d0.7" in ng and ng["knn_a05_k1"]["top_k"] == 1 and "knn_a0_or" in ng
    assert "attach_or" in exps["hgnn_w2v_bge_h0loss"][1] and "attach_or" not in exps["hgnn_w2v_bge_h0loss_l2"][1]


def test_knn_k0_is_hypothesis_only(ctx):
    """k = 0 : aucun voisin ; avec l'hypothèse Whisper q' = norm(a*h + (1-a)*t_hyp) ; sans hypothèse : erreur explicite."""
    from hgnn_v2.infer import query_vectors
    import pytest
    cfg = copy.deepcopy(ctx.cfg)
    cfg["inference"].update({"mode": "knn", "knn_alpha": 0.5, "top_k": 0, "use_asr": True})
    df, store = ctx.data["valid"], ctx.stores["valid"]
    m = build_model(cfg, ctx.stores["train"].dim, ctx.tenc.dim).eval()
    hyps = df["text"].tolist()
    v = query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc, hyps=hyps)
    h0 = torch.nn.functional.normalize(m.h0_nodes(list(range(len(df))), store, "cpu"), dim=-1).detach().numpy()
    t = ctx.tenc.encode(hyps)
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    ref = 0.5 * h0 + 0.5 * t
    ref = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-9)
    assert np.allclose(v, ref, atol=1e-4)
    cfg["inference"]["use_asr"] = False
    with pytest.raises(ValueError):
        query_vectors(m, ctx.graph, ctx.stores["train"], store, df, cfg, "cpu", ctx.tenc)


def test_k0_and_nn_variants_registered():
    from hgnn_v2 import experiments as E
    assert E.INFER["knn_a05_w_k0"]["top_k"] == 0 and E.INFER["knn_a05_w_k0"]["use_asr"]
    assert E.INFER["knn_a0_k1"]["top_k"] == 1 and E.INFER["knn_a0_k1"]["knn_alpha"] == 0.0


def test_audio_infonce_positive_pairs():
    from hgnn_v2.losses import audio_infonce
    g = torch.tensor([0, 0, 1, 1])
    near = torch.tensor([[1., 0.], [1., 0.05], [0., 1.], [0.05, 1.]])
    far = torch.tensor([[1., 0.], [0., 1.], [1., 0.05], [0.05, 1.]])      # paires du même groupe éloignées
    assert audio_infonce(near, g, 0.07) < audio_infonce(far, g, 0.07)
    assert float(audio_infonce(near, torch.tensor([0, 1, 2, 3]), 0.07)) == 0.0   # aucun positif : perte nulle
    h = near.clone().requires_grad_(True)
    audio_infonce(h, g, 0.07).backward()
    assert torch.isfinite(h.grad).all() and h.grad.abs().sum() > 0


def test_group_order_covers_all_and_pairs():
    from hgnn_v2.pipeline import group_order
    gid = np.repeat(np.arange(6), [4, 2, 1, 3, 2, 4])
    o = group_order(gid, np.random.default_rng(0), 2)
    assert sorted(o.tolist()) == list(range(len(gid)))
    pos = {int(i): k for k, i in enumerate(o)}
    same_adjacent = sum(abs(pos[i] - pos[j]) == 1 for i in range(len(gid)) for j in range(i + 1, len(gid)) if gid[i] == gid[j])
    assert same_adjacent >= 6                                           # au moins une paire adjacente par groupe de taille >= 2


def test_aa_config_and_hash_unchanged():
    from hgnn_v2.config import config_hash
    base = {"run": {"output_root": "r"}, "datasets": [{"name": "d", "train": "t.csv"}]}
    c0 = resolve(copy.deepcopy(base), "ablation_nohgnn")
    c1 = resolve(copy.deepcopy(base), "ablation_nohgnn")
    assert config_hash(c0) == config_hash(c1)
    c_aa = resolve(base | {"train": {"aa": {"weight": 1.0}}}, "ablation_nohgnn")
    c_sm = resolve(base | {"train": {"aa": {"sampler": True}}}, "ablation_nohgnn")
    assert len({config_hash(c0), config_hash(c_aa), config_hash(c_sm)}) == 3
    with pytest.raises(ValueError):
        resolve(base | {"train": {"aa": {"weight": 1.0}}}, "hgnn")           # pas de graphe requis


def test_train_with_audio_audio_term(tmp_path):
    from hgnn_v2.pipeline import train_one
    p = make(tmp_path / "data")
    cfg = resolve({"run": {"output_root": str(tmp_path / "runs"), "seed": [0]},
                   "datasets": [{"name": "s", **p}],
                   "encoders": {"audio": {"name": "dummy"}, "text": {"name": "dummy"}, "min_duration_s": 0.1,
                                "num_workers": 0},
                   "train": {"epochs": 2, "batch_size": 16, "patience": 0, "aa": {"weight": 1.0}}}, "ablation_nohgnn")
    c = prepare(cfg)
    rdir = tmp_path / "rd"
    rdir.mkdir()
    m = train_one(c, 0, rdir)
    assert (rdir / "model.pt").exists()
    import json
    assert all(np.isfinite(h["train_loss"]) for h in json.load(open(rdir / "history.json")))
