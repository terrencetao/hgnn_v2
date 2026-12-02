"""orphans.py -- blocs d'orphelins, masquage des arêtes et échantillonnage des sources d'un nœud audio."""
import numpy as np


class Sources:
    """Sources entrantes d'un nœud audio : textes (vecteurs bruts) et audios (indices globaux)."""
    __slots__ = ("t_vec", "t_w", "a_ids", "a_w")

    def __init__(self):
        self.t_vec, self.t_w, self.a_ids, self.a_w = [], [], [], []

    def __len__(self):
        return len(self.t_w) + len(self.a_ids)


def make_blocks(n_groups, fraction, rng):
    """Partition aléatoire des groupes en blocs d'environ `fraction` de l'ensemble (>= 1 groupe par bloc)."""
    nb = max(int(round(1.0 / max(fraction, 1e-6))), 1)
    perm = rng.permutation(n_groups)
    return [np.sort(b) for b in np.array_split(perm, nb) if len(b)]


class Sampler:
    """Dérive les sources d'un audio sous un masque d'orphelins.

    Règle (graphe stocké inchangé) :
      - groupe orphelin O : on retire TOUTES les arêtes sortantes dont la source est dans un groupe de O
        (textes, traductions, audios frères) ; on retire aussi les arêtes entrantes de poids 1 des orphelins ;
      - on garde les arêtes entrantes d'un orphelin venant de groupes voisins non orphelins.
    """

    def __init__(self, graph, cfg, rng):
        self.g, self.rng = graph, rng
        gc = cfg["graph"]
        self.t2a, self.a2a = gc["text_to_audio"], gc["audio_to_audio"]
        self.wgroup = gc["group_weight"]
        self.top_k = gc["similarity"]["top_k"] or 10 ** 9
        self.cap = gc["similarity"]["max_audio_per_group"]

    def sources(self, a, orphan_groups, isolated=False, fanout=None, extra_text=None):
        """orphan_groups : masque bool (G,) ; isolated : aucune source ; fanout : max de sources (None = toutes).
        extra_text : (vec, poids) d'un texte supplémentaire (stage2 : hypothèse Whisper)."""
        s = Sources()
        if isolated:
            return s
        g = self.g.audio_group[a]
        cand = []                                             # (priorité, kind, ref, poids)
        if not orphan_groups[g]:                              # arêtes de groupe intactes
            if self.t2a:
                for t in self.g.g_texts(g):
                    cand.append((0, "t", self.g.text_vec[t], self.wgroup))
            if self.a2a:
                for b in self.g.g_audios(g):
                    if b != a:
                        cand.append((0, "a", int(b), self.wgroup))
        if extra_text is not None and self.t2a:
            cand.append((0, "t", extra_text[0], extra_text[1]))
        nb, sims = self.g.neighbours(g, exclude=orphan_groups, k=self.top_k)
        for h, w in zip(nb, sims):
            if self.t2a:
                for t in self.g.g_texts(h):
                    cand.append((1, "t", self.g.text_vec[t], w))
            if self.a2a:
                aud = self.g.g_audios(h)
                if self.cap and len(aud) > self.cap:
                    aud = self.rng.choice(aud, self.cap, replace=False)
                for b in aud:
                    cand.append((1, "a", int(b), w))
        if fanout is not None and len(cand) > fanout:
            first = [c for c in cand if c[0] == 0]
            rest = [c for c in cand if c[0] == 1]
            room = max(fanout - len(first), 0)
            if len(first) > fanout:
                first = [first[i] for i in self.rng.choice(len(first), fanout, replace=False)]
            rest = [rest[i] for i in self.rng.choice(len(rest), min(room, len(rest)), replace=False)] if room else []
            cand = first + rest
        for _, k, ref, w in cand:
            if k == "t":
                s.t_vec.append(ref)
                s.t_w.append(w)
            else:
                s.a_ids.append(ref)
                s.a_w.append(w)
        return s
