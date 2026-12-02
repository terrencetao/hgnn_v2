"""infer.py -- vecteurs de requête pour les modes d'inférence whisper | isolated | refine.

Règles : pas d'arête requête-requête ; les états de référence ne sont jamais modifiés ; seules des arêtes
référence -> requête sont ajoutées ; le texte de test n'entre jamais dans le graphe (sauf l'hypothèse Whisper).
"""
import numpy as np
import torch
import torch.nn.functional as F

from .config import log
from .orphans import Sampler, Sources


def _group_audio_score(qh, ref_h0, graph):
    """Sim cosinus max par groupe entre requêtes (n,d) et audios de référence : (n,G)."""
    q = F.normalize(qh, dim=-1)
    r = F.normalize(ref_h0, dim=-1)
    order = torch.as_tensor(graph.g_audio_idx, device=r.device)
    r = r[order]
    off = graph.g_audio_off[:-1]
    out = torch.full((len(q), graph.G), -2.0, device=q.device)
    sim = q @ r.T
    nz = np.diff(graph.g_audio_off) > 0
    # max par segments via boucle sur les segments non vides (vectorisé par reduceat côté numpy)
    sim_np = sim.cpu().numpy()
    mx = np.maximum.reduceat(sim_np, off[nz], axis=1)
    out[:, torch.as_tensor(np.where(nz)[0], device=q.device)] = torch.as_tensor(mx, device=q.device)
    return out.cpu().numpy()


@torch.no_grad()
def _audio_neighbors(model, graph, store_train, h0, df_q, cfg, device, bad_groups, own_group_exclude, qtext=None):
    """Voisins purement audio-audio : pour chaque requête, indices des k audios de référence les plus proches en h0
    (cosinus >= min_sim, repli sur le premier) et leurs similarités. Partagé par les modes knn et attach.

    DIAGNOSTIC « oracle » (inference.neighbors = "oracle", qtext = vecteurs texte GOLD des requêtes) : les voisins sont
    les audios de référence dont le TEXTE est le plus proche du texte gold (phrase identique exclue : pas de fuite).
    inference.oracle_frac (défaut 1) = part des k voisins choisis ainsi, le reste étant complété par les plus proches
    audios habituels. Les POIDS restent les cosinus audio h0 de la requête avec le voisin retenu : seule la SÉLECTION
    change, ce qui isole le défaut de sélection du défaut d'agrégation."""
    inf = cfg["inference"]
    k, min_sim = inf["top_k"], inf["min_sim"]
    ref = F.normalize(model.h0_nodes(list(range(graph.A)), store_train, device), dim=-1)
    q = F.normalize(h0, dim=-1)
    sim = (q @ ref.T).cpu().numpy()                                    # (n, A)
    a_group = np.asarray(graph.audio_group)
    bad = np.zeros(graph.G, bool)
    gi = {g: i for i, g in enumerate(graph.gids)}
    for g in (bad_groups or []):
        if g in gi:
            bad[gi[g]] = True
    own = np.array([gi.get(g, -1) for g in df_q["gid"]]) if own_group_exclude else None
    oracle = None
    if inf.get("neighbors", "audio") == "oracle":
        if qtext is None:
            raise ValueError("inference.neighbors=oracle : vecteurs texte gold manquants")
        tv = graph.text_vec[graph.audio_text]
        tv = tv / (np.linalg.norm(tv, axis=1, keepdims=True) + 1e-9)
        qt = np.asarray(qtext, np.float32)
        qt = qt / (np.linalg.norm(qt, axis=1, keepdims=True) + 1e-9)
        tsim, oracle = qt @ tv.T, True                                  # (n, A)
    frac = float(inf.get("oracle_frac", 1.0))
    picks, ws = [], []
    for i in range(len(q)):
        if k <= 0:                                                      # k = 0 : aucun voisin (contrôle : hypothèse Whisper seule)
            picks.append([])
            ws.append(np.zeros(0, np.float32))
            continue
        s_i = np.where(bad[a_group], -np.inf, sim[i])
        if own is not None and own[i] >= 0:
            s_i = np.where(a_group == own[i], -np.inf, s_i)
        order = np.argsort(-s_i)[:k]
        pick = [int(a) for a in order if s_i[a] >= min_sim and np.isfinite(s_i[a])] or [int(order[0])]
        if oracle is not None:
            st = np.where(bad[a_group] | (tsim[i] >= 0.999), -np.inf, tsim[i])          # phrase identique : exclue
            if own is not None and own[i] >= 0:
                st = np.where(a_group == own[i], -np.inf, st)
            n_or = k if frac >= 1 else int(round(frac * k))
            top = [int(a) for a in np.argsort(-st)[:n_or] if np.isfinite(st[a])]
            rest = [a for a in pick if a not in top][:max(k - len(top), 0)]
            pick = (top + rest)[:k] or pick
        picks.append(pick)
        ws.append(np.maximum(sim[i][pick], 1e-3) if oracle is not None else np.maximum(s_i[pick], 1e-3))
    return q.cpu().numpy(), picks, ws


def _knn_vectors(model, graph, store_train, h0, df_q, cfg, device, bad_groups, own_group_exclude, hv=None, qtext=None):
    """Contrôle sans HGNN : voisins = audios de référence les plus proches en h0 (cosinus) ; agrégation FIXE =
    moyenne des vecteurs texte de leurs groupes pondérée par la similarité ; q' = norm(a*q + (1-a)*moy).
    a = inference.knn_alpha (1 = isolated, 0 = texte des voisins seul). Aucun paramètre appris.
    hv (n,d) : embeddings des hypothèses Whisper (inference.use_asr) ajoutés comme un voisin texte de poids 1."""
    alpha = float(cfg["inference"]["knn_alpha"])
    qn, picks, ws = _audio_neighbors(model, graph, store_train, h0, df_q, cfg, device, bad_groups, own_group_exclude, qtext)
    tv = graph.text_vec[graph.audio_text]                              # (A, d) texte propre de chaque audio
    out = np.zeros((len(qn), tv.shape[1]), np.float32)
    for i in range(len(qn)):
        num, den = (ws[i][:, None] * tv[picks[i]]).sum(0), ws[i].sum()      # k = 0 : num = 0, den = 0 (+ hypothèse : voir ci-dessous)
        if hv is not None:
            num, den = num + hv[i], den + 1.0
        if den <= 0:
            raise ValueError("kNN avec k=0 sans hypothèse ASR (use_asr) : aucun vecteur à mélanger")
        m = num / den
        m /= np.linalg.norm(m) + 1e-9
        v = alpha * qn[i] + (1 - alpha) * m
        out[i] = v / (np.linalg.norm(v) + 1e-9)
    return out


@torch.no_grad()
def query_vectors(model, graph, store_train, store_q, df_q, cfg, device, tenc, hyps=None, bad_groups=None,
                  own_group_exclude=False, rng=None):
    """Retourne (n,d) : représentation finale de chaque audio de df_q (numpy float32)."""
    model.eval()
    inf = cfg["inference"]
    mode = inf["mode"] if (model.L > 0 or inf["mode"] == "knn") else "isolated"   # knn n'utilise que h0 : OK sans HGNN
    n = len(df_q)
    h0 = model.h0_nodes(list(range(n)), store_q, device)
    if mode == "isolated":
        return h0.cpu().numpy()
    use_asr = bool(inf.get("use_asr", False))
    hv = None
    qtext = None
    if inf.get("neighbors", "audio") == "oracle" and mode in ("knn", "attach"):
        qtext = tenc.encode(df_q["text"].tolist())                     # texte GOLD : diagnostic uniquement
    if mode == "knn":
        if use_asr:
            if hyps is None:
                raise ValueError("inference.use_asr : transcriptions manquantes")
            hv = tenc.encode(hyps)
        return _knn_vectors(model, graph, store_train, h0, df_q, cfg, device, bad_groups, own_group_exclude, hv, qtext)
    rng = rng or np.random.default_rng(0)
    sampler = Sampler(graph, cfg, rng)
    G = graph.G
    base_excl = np.zeros(G, bool)
    if bad_groups:
        gi = {g: i for i, g in enumerate(graph.gids)}
        for g in bad_groups:
            if g in gi:
                base_excl[gi[g]] = True
    own = None
    if own_group_exclude:
        gi = {g: i for i, g in enumerate(graph.gids)}
        own = np.array([gi.get(g, -1) for g in df_q["gid"]])
    use_a = inf["use_audio_neighbors"] and cfg["graph"]["audio_to_audio"]
    t2a = cfg["graph"]["text_to_audio"]
    k, min_sim, cap = inf["top_k"], inf["min_sim"], cfg["graph"]["similarity"]["max_audio_per_group"]
    ref_h0 = model.h0_nodes(list(range(graph.A)), store_train, device) if (mode == "refine" and use_a) else None

    if mode == "whisper":
        if hyps is None:
            raise ValueError("mode whisper : transcriptions manquantes")
        hv = tenc.encode(hyps)

    def build_sources(qvecs, qh_dev, extra_text=None):
        gs_audio = _group_audio_score(qh_dev, ref_h0, graph) if ref_h0 is not None else None
        srcs = []
        for i in range(n):
            ex = base_excl
            if own is not None and own[i] >= 0:
                ex = base_excl.copy()
                ex[own[i]] = True
            groups, sims = graph.search_groups(qvecs[i], k, min_sim, exclude=ex,
                                               a_group_vec=None if gs_audio is None else gs_audio[i])
            s = Sources()
            if extra_text is not None and t2a:
                s.t_vec.append(extra_text[i])
                s.t_w.append(1.0)
            for g, w in zip(groups, sims):
                w = max(w, 1e-3)
                if t2a:
                    for t in graph.g_texts(g):
                        s.t_vec.append(graph.text_vec[t])
                        s.t_w.append(w)
                if use_a and cfg["graph"]["audio_to_audio"]:
                    aud = graph.g_audios(g)
                    if cap and len(aud) > cap:
                        aud = rng.choice(aud, cap, replace=False)
                    for b in aud:
                        s.a_ids.append(int(b))
                        s.a_w.append(w)
            srcs.append(s)
        return srcs

    no_orph = np.zeros(G, bool)
    ref_fn = lambda node, hop: sampler.sources(node, no_orph, fanout=None)

    def finish(srcs):
        ids = sorted({b for s in srcs for b in s.a_ids})
        levels = None
        if ids and model.L > 0:
            _, levels = model.encode_nodes(ids, ref_fn, store_train, device, depth=model.L - 1, detach_hop2=False)
        return model.propagate_query(h0, srcs, levels, device).cpu().numpy()

    if mode == "attach":
        # Insertion dans le graphe : voisins choisis comme en knn (audio-audio, h0 seul), mais la requête devient un
        # nœud relié au texte propre de chaque voisin (t->a) et à ces audios (a->a) ; le GNN entraîné propage ensuite.
        hva = None
        if use_asr:
            if hyps is None:
                raise ValueError("inference.use_asr : transcriptions manquantes")
            hva = tenc.encode(hyps)
        _, picks, ws = _audio_neighbors(model, graph, store_train, h0, df_q, cfg, device, bad_groups, own_group_exclude, qtext)
        srcs = []
        for i in range(n):
            s = Sources()
            if hva is not None and t2a:
                s.t_vec.append(hva[i])
                s.t_w.append(1.0)
            for a, w in zip(picks[i], ws[i]):
                if t2a:
                    s.t_vec.append(graph.text_vec[graph.audio_text[a]])
                    s.t_w.append(float(w))
                if use_a:
                    s.a_ids.append(int(a))
                    s.a_w.append(float(w))
            srcs.append(s)
        return finish(srcs)
    if mode == "whisper":
        return finish(build_sources(hv, h0, extra_text=hv))
    qh = h0
    out = None
    for it in range(max(int(inf["n_iter"]), 1)):
        qvecs = F.normalize(qh, dim=-1).cpu().numpy()
        srcs = build_sources(qvecs, qh)
        out = finish(srcs)
        qh = torch.as_tensor(out, device=device)
        log.info("refine : itération %d/%d", it + 1, inf["n_iter"])
    return out
