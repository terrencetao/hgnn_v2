"""losses.py -- InfoNCE audio<->texte (ancre texte) et distance cosinus (style SAMU)."""
import torch
import torch.nn.functional as F


def infonce(h_audio, t_vec, gids, tau, symmetric=False, mask_false_neg=True):
    """h_audio, t_vec : (B,d) ; gids : (B,) tenseur d'entiers (groupe de phrase).
    Les audios de même groupe que l'ancre (autres que l'appariement) sont masqués comme faux négatifs."""
    a, t = F.normalize(h_audio, dim=-1), F.normalize(t_vec, dim=-1)
    logits = t @ a.T / tau
    if mask_false_neg:
        same = gids[:, None] == gids[None, :]
        eye = torch.eye(len(a), dtype=torch.bool, device=a.device)
        logits = logits.masked_fill(same & ~eye, float("-inf"))
    tgt = torch.arange(len(a), device=a.device)
    loss = F.cross_entropy(logits, tgt)
    if symmetric:
        loss = 0.5 * (loss + F.cross_entropy(logits.T, tgt))
    return loss


def cosine(h_audio, t_vec):
    return (1.0 - F.cosine_similarity(h_audio, t_vec, dim=-1)).mean()


def audio_infonce(h_audio, gids, tau):
    """InfoNCE audio<->audio (positifs multiples, type SupCon) : deux audios du même groupe (même contenu : même
    transcription, ou même identifiant de phrase parallèle) sont positifs, tous les autres audios du lot négatifs.
    Les lignes sans positif dans le lot sont ignorées (perte nulle si aucun audio n'a de positif)."""
    a = F.normalize(h_audio, dim=-1)
    n = len(a)
    logits = (a @ a.T / tau).masked_fill(torch.eye(n, dtype=torch.bool, device=a.device), float("-inf"))
    pos = (gids[:, None] == gids[None, :]) & ~torch.eye(n, dtype=torch.bool, device=a.device)
    has = pos.any(1)
    if not bool(has.any()):
        return h_audio.sum() * 0.0
    logp = F.log_softmax(logits, dim=1).masked_fill(~pos, 0.0)
    per = -logp.sum(1) / pos.sum(1).clamp(min=1)
    return per[has].mean()
