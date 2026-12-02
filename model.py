"""model.py -- pooling attentif, projection, HGNN SAGE (PyTorch pur) texte -> audio.

Le texte n'a aucun paramètre : ses vecteurs bruts sont des entrées fixes. Seul l'audio est projeté puis mis à jour.
h0 = tanh(W AttPool(X)); h^(l) = h^(l-1) + act(W_s h^(l-1) + W_t mean_t(texte brut) + W_a mean_a(h^(l-1) des audios voisins)).
`layers = 0` donne l'ablation sans HGNN (pooling + projection seulement).
"""
import numpy as np
import torch
import torch.nn as nn


class AttentivePooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x, mask):
        s = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        return torch.einsum("bt,btd->bd", torch.softmax(s, dim=-1), x)


class SAGELayer(nn.Module):
    def __init__(self, d, dropout, residual, last):
        super().__init__()
        self.lin_s = nn.Linear(d, d)
        self.lin_t = nn.Linear(d, d, bias=False)
        self.lin_a = nn.Linear(d, d, bias=False)
        self.drop, self.residual, self.last = nn.Dropout(dropout), residual, last

    def forward(self, h, m_t, m_a):
        out = self.drop(self.lin_s(h) + self.lin_t(m_t) + self.lin_a(m_a))
        if not self.last:
            out = torch.tanh(out)
        return h + out if self.residual else out


def wmean(vals, w, tgt, n):
    """Moyenne pondérée par cible : vals (m,d), w (m,), tgt (m,) -> (n,d) ; 0 si aucune source."""
    d = vals.shape[1]
    num = torch.zeros(n, d, device=vals.device, dtype=vals.dtype).index_add_(0, tgt, vals * w[:, None])
    den = torch.zeros(n, device=vals.device, dtype=vals.dtype).index_add_(0, tgt, w)
    return num / den.clamp_min(1e-8)[:, None]


class HGNNModel(nn.Module):
    def __init__(self, audio_dim, d, layers=2, dropout=0.1, residual=True):
        super().__init__()
        self.d = d
        self.pool = AttentivePooling(audio_dim)
        self.proj = nn.Linear(audio_dim, d)
        self.layers = nn.ModuleList([SAGELayer(d, dropout, residual, last=(i == layers - 1)) for i in range(layers)])

    @property
    def L(self):
        return len(self.layers)

    def encode_audio(self, x, mask):
        return torch.tanh(self.proj(self.pool(x.float(), mask)))

    def h0_nodes(self, nodes, store, device, chunk=128):
        """h0 pour une liste de nœuds (même ordre), par paquets."""
        outs = []
        for s in range(0, len(nodes), chunk):
            x, m = store.batch(nodes[s:s + chunk], device)
            outs.append(self.encode_audio(x, m))
        return torch.cat(outs) if outs else torch.zeros(0, self.d, device=device)

    # ---- sources -> tenseurs
    def _text_part(self, srcs, n, device):
        vecs, ws, tg = [], [], []
        for i, s in enumerate(srcs):
            for v, w in zip(s.t_vec, s.t_w):
                vecs.append(v)
                ws.append(w)
                tg.append(i)
        if not vecs:
            return torch.zeros(n, self.d, device=device)
        v = torch.as_tensor(np.stack(vecs), device=device, dtype=torch.float32)
        return wmean(v, torch.tensor(ws, device=device, dtype=torch.float32), torch.tensor(tg, device=device), n)

    def _audio_part(self, srcs, n, H, pos, device):
        rows, ws, tg = [], [], []
        for i, s in enumerate(srcs):
            for b, w in zip(s.a_ids, s.a_w):
                rows.append(pos[b])
                ws.append(w)
                tg.append(i)
        if not rows:
            return torch.zeros(n, self.d, device=device)
        return wmean(H[torch.tensor(rows, device=device)], torch.tensor(ws, device=device, dtype=torch.float32),
                     torch.tensor(tg, device=device), n)

    # ---- calcul récursif sur le sous-graphe
    def encode_nodes(self, nodes, srcs_fn, store, device, depth=None, detach_hop2=True):
        """États h^(j) pour j = 0..depth des `nodes` (indices audio du graphe de référence).
        srcs_fn(node, hop) -> Sources (échantillonnage sous masque). Retourne (top, levels) avec
        top = h^(depth)[nodes] dans l'ordre de `nodes`, levels[j] = (H_j, pos_j) sur l'ensemble T_j."""
        D = self.L if depth is None else depth
        nodes = list(dict.fromkeys(int(n) for n in nodes))
        hop = {n: 0 for n in nodes}
        srcs = {}
        T = {D: nodes}
        for j in range(D, 0, -1):
            cur = T[j]
            for n in cur:
                if n not in srcs:
                    srcs[n] = srcs_fn(n, hop[n])
                for b in srcs[n].a_ids:
                    if b not in hop:
                        hop[b] = hop[n] + 1
            union = list(dict.fromkeys(list(cur) + [b for n in cur for b in srcs[n].a_ids]))
            T[j - 1] = sorted(union, key=lambda n: hop[n])           # stable : proches d'abord
        # le tri par hop peut réordonner les niveaux supérieurs : on les trie de la même façon
        for j in range(D, 0, -1):
            T[j] = sorted(T[j], key=lambda n: hop[n])
        T0 = T[0]
        ngrad = sum(1 for n in T0 if hop[n] <= 1) if detach_hop2 else len(T0)
        with torch.set_grad_enabled(torch.is_grad_enabled()):
            Hg = self.h0_nodes(T0[:ngrad], store, device)
        if ngrad < len(T0):
            with torch.no_grad():
                Hn = self.h0_nodes(T0[ngrad:], store, device)
            H = torch.cat([Hg, Hn])
        else:
            H = Hg
        pos = {n: i for i, n in enumerate(T0)}
        levels = {0: (H, pos)}
        for j in range(1, D + 1):
            Tj = T[j]
            Hp, pp = levels[j - 1]
            idx = torch.tensor([pp[n] for n in Tj], device=device)
            h = Hp[idx]
            ss = [srcs[n] for n in Tj]
            m_t = self._text_part(ss, len(Tj), device)
            m_a = self._audio_part(ss, len(Tj), Hp, pp, device)
            layer = self.layers[j - 1]
            levels[j] = (layer(h, m_t, m_a), {n: i for i, n in enumerate(Tj)})
        Ht, pt = levels[D]
        top = Ht[torch.tensor([pt[n] for n in nodes], device=device)]
        return top, levels

    # ---- requêtes virtuelles (inférence) : états de référence déjà calculés
    def propagate_query(self, h0, q_srcs, levels, device):
        """Applique les L couches à des requêtes sans arête sortante. `levels` : niveaux 0..L-1 des audios de référence."""
        h = h0
        for l, layer in enumerate(self.layers, start=1):
            m_t = self._text_part(q_srcs, len(q_srcs), device)
            if levels:
                Hp, pp = levels[l - 1]
                m_a = self._audio_part(q_srcs, len(q_srcs), Hp, pp, device)
            else:
                m_a = torch.zeros_like(m_t)
            h = layer(h, m_t, m_a)
        return h
