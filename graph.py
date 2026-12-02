"""graph.py -- graphe de référence au niveau des groupes de phrases.

Le graphe stocké ne contient que : groupes, textes (vecteurs bruts), audios, et pour chaque groupe ses voisins
(top-k groupes les plus proches par similarité de TEXTE). Les arêtes sont dérivées à la demande par l'échantillonneur :
  - arêtes de groupe (poids 1) : textes du groupe -> audios du groupe, audio frère -> audio ;
  - arêtes de voisinage (poids = similarité) : textes et audios des groupes voisins -> audios du groupe.
Aucune arête audio -> texte. Le masquage des orphelins se fait à la volée, le graphe stocké n'est jamais modifié.
"""
import numpy as np

from .config import cache_root, log, sha


class GroupGraph:
    def __init__(self, d):
        self.__dict__.update(d)
        self.G = len(self.g_text_off) - 1
        self.A = len(self.audio_group)
        self.T = len(self.text_group)

    # accès CSR
    def g_texts(self, g):
        return np.arange(self.g_text_off[g], self.g_text_off[g + 1])

    def g_audios(self, g):
        return self.g_audio_idx[self.g_audio_off[g]:self.g_audio_off[g + 1]]

    def neighbours(self, g, exclude=None, k=None):
        """Voisins valides (hors `exclude`, masque booléen sur les groupes), au plus k."""
        idx, sim = self.nbr_idx[g], self.nbr_sim[g]
        out_i, out_s = [], []
        for j, s in zip(idx, sim):
            if j < 0:
                break
            if exclude is not None and exclude[j]:
                continue
            out_i.append(int(j))
            out_s.append(float(s))
            if k is not None and len(out_i) >= k:
                break
        return out_i, out_s

    def search_groups(self, qvec, k, min_sim, exclude=None, audio_vec=None, a_group_vec=None):
        """Top-k groupes pour une requête : score = max(sim texte du groupe, sim audio si fourni).
        Repli top-1 si rien ne dépasse min_sim. Retourne (liste de gids internes, liste de sims)."""
        sim_t = self.text_vec @ qvec                                    # (T,)
        score = np.maximum.reduceat(sim_t, self.g_text_off[:-1])        # (G,)
        if a_group_vec is not None:                                     # sim audio de référence, max par groupe
            sim_a = a_group_vec
            score = np.maximum(score, sim_a)
        if exclude is not None:
            score = np.where(exclude, -np.inf, score)
        order = np.argsort(-score)
        pick = [int(g) for g in order[:k] if score[g] >= min_sim and np.isfinite(score[g])]
        if not pick:
            pick = [int(order[0])]
        return pick, [float(score[g]) for g in pick]


def build_graph(train, tenc, cfg):
    """Construit (ou charge du cache) le GroupGraph du split train."""
    sc = cfg["graph"]["similarity"]
    key = sha(tenc.name, tenc.ckpt, sc["top_k"], sc["threshold"], sc["min_sim"], sc["max_sim"], sc["store_factor"],
              *train["gid"].tolist(), *train["text"].tolist())
    f = cache_root(cfg) / "graph" / f"graph_{key}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        g = GroupGraph({k: z[k] for k in z.files})
        log.info("Graphe en cache : %s (%d groupes, %d textes, %d audios)", f.name, g.G, g.T, g.A)
        diagnostics(g, cfg)
        return g

    gids = list(dict.fromkeys(train["gid"]))
    gidx = {g: i for i, g in enumerate(gids)}
    audio_group = train["gid"].map(gidx).values.astype(np.int64)

    # textes uniques par groupe, triés par groupe (CSR contiguë)
    keys = sorted(set(zip(audio_group.tolist(), train["text"].tolist())))
    text_group = np.array([k[0] for k in keys], np.int64)
    text_str = [k[1] for k in keys]
    tpos = {k: i for i, k in enumerate(keys)}
    audio_text = np.array([tpos[(g, t)] for g, t in zip(audio_group, train["text"])], np.int64)
    text_vec = tenc.encode(text_str)
    G = len(gids)
    g_text_off = np.searchsorted(text_group, np.arange(G + 1)).astype(np.int64)
    order = np.argsort(audio_group, kind="stable")
    g_audio_idx = order.astype(np.int64)
    g_audio_off = np.searchsorted(audio_group[order], np.arange(G + 1)).astype(np.int64)

    cen = np.add.reduceat(text_vec, g_text_off[:-1], axis=0)
    cen /= np.linalg.norm(cen, axis=1, keepdims=True) + 1e-8

    topk = sc["top_k"]
    K = int(np.ceil(topk * sc["store_factor"])) if topk else 50
    K = min(K, max(G - 1, 1))
    nbr_idx = -np.ones((G, K), np.int64)
    nbr_sim = np.zeros((G, K), np.float32)
    lo = sc["min_sim"] if topk else sc["threshold"]
    for s in range(0, G, 2048):
        sim = cen[s:s + 2048] @ cen.T
        sim[np.arange(len(sim)), np.arange(s, s + len(sim))] = -1.0
        top = np.argsort(-sim, axis=1)[:, :K]
        for r in range(len(sim)):
            c = 0
            for j in top[r]:
                v = sim[r, j]
                if v < lo or (sc["max_sim"] is not None and v > sc["max_sim"]):
                    continue
                nbr_idx[s + r, c], nbr_sim[s + r, c] = j, v
                c += 1
    d = dict(audio_group=audio_group, audio_text=audio_text, text_group=text_group, text_vec=text_vec,
             text_str=np.array(text_str, dtype=object), g_text_off=g_text_off, g_audio_idx=g_audio_idx,
             g_audio_off=g_audio_off, centroid=cen, nbr_idx=nbr_idx, nbr_sim=nbr_sim,
             gids=np.array(gids, dtype=object))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **d)
    g = GroupGraph(d)
    log.info("Graphe construit : %d groupes, %d textes, %d audios -> %s", g.G, g.T, g.A, f.name)
    diagnostics(g, cfg)
    return g


def diagnostics(g, cfg):
    topk = cfg["graph"]["similarity"]["top_k"] or 10 ** 9
    valid = g.nbr_idx >= 0
    cnt = np.minimum(valid.sum(1), topk)
    sims = g.nbr_sim[valid]
    log.info("Voisins hors groupe : %.1f %% de groupes sans voisin | nombre moyen %.2f, médian %.0f",
             100 * float((cnt == 0).mean()), float(cnt.mean()), float(np.median(cnt)))
    if len(sims):
        q = np.quantile(sims, [0.1, 0.5, 0.9])
        log.info("Similarité des voisins : p10 %.2f, médiane %.2f, p90 %.2f ; > 0.95 : %.1f %%",
                 q[0], q[1], q[2], 100 * float((sims > 0.95).mean()))
        if (sims > 0.95).mean() > 0.2:
            log.warning("Beaucoup de quasi-doublons (> 0.95) parmi les voisins : voir graph.similarity.max_sim")
    sizes = np.diff(g.g_audio_off)
    log.info("Groupes : %d audios max %d, moyenne %.2f", len(sizes), sizes.max(), sizes.mean())
