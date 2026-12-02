"""features.py -- encodeurs gelés : audio (XLS-R, w2v-BERT 2.0, dummy) et texte (LaBSE, BGE-M3, dummy).

Extraction UNE fois, sur CPU ou GPU, puis cache disque indexé par le contenu (hash).
"""
from pathlib import Path

import numpy as np
import torch

from .config import cache_root, log, sha


# ------------------------------------------------------------------ audio
def load_wave(path, sr):
    wav = None
    try:
        import soundfile as sf
        wav, fs = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        try:
            import torchaudio
            w, fs = torchaudio.load(path)
            wav = w.mean(0).numpy()
        except Exception:
            from scipy.io import wavfile
            fs, w = wavfile.read(path)
            wav = w.astype(np.float32)
            if w.dtype == np.int16:
                wav /= 32768.0
    if wav.ndim > 1:
        wav = wav.mean(1)
    if fs != sr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(fs), int(sr))
        wav = resample_poly(wav, sr // g, int(fs) // g).astype(np.float32)
    return wav.astype(np.float32)


def prep_wave(wav, mode):
    if len(wav) < 1600:
        wav = np.pad(wav, (0, 1600 - len(wav)))
    if mode == "maxabs":
        m = float(np.abs(wav).max())
        return wav / m if m > 1e-8 else wav
    return (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)


class FeatureStore:
    """Frames gelées fp16, longueur variable, sans padding (memmap)."""

    def __init__(self, prefix):
        prefix = Path(prefix)
        z = np.load(prefix.with_suffix(".npz"))
        self.offsets, self.lengths, self.dim = z["offsets"], z["lengths"], int(z["dim"])
        self.mm = np.memmap(prefix.with_suffix(".f16"), dtype=np.float16, mode="r").reshape(-1, self.dim)

    def __len__(self):
        return len(self.lengths)

    def batch(self, idx, device="cpu"):
        idx = np.asarray(idx, dtype=np.int64)
        L = self.lengths[idx]
        x = np.zeros((len(idx), int(L.max()), self.dim), dtype=np.float16)
        mask = np.zeros((len(idx), int(L.max())), dtype=bool)
        for j, i in enumerate(idx):
            x[j, :L[j]] = self.mm[self.offsets[i]:self.offsets[i] + L[j]]
            mask[j, :L[j]] = True
        return torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)


class _WavDS(torch.utils.data.Dataset):
    def __init__(self, paths, sr, mode):
        self.paths, self.sr, self.mode = paths, sr, mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return i, prep_wave(load_wave(self.paths[i], self.sr), self.mode)


def _collate(batch):
    idx = [b[0] for b in batch]
    lens = torch.tensor([len(b[1]) for b in batch])
    x = torch.zeros(len(batch), int(lens.max()))
    m = torch.zeros(len(batch), int(lens.max()), dtype=torch.long)
    for j, (_, w) in enumerate(batch):
        x[j, :len(w)] = torch.from_numpy(w)
        m[j, :len(w)] = 1
    return idx, x, m, lens


def _dummy_frames(wav, dim=64, hop=320):
    """Encodeur de test : trames de log-énergie par bande, projetées aléatoirement (déterministe)."""
    n = max(len(wav) // hop, 1)
    fr = wav[: n * hop].reshape(n, hop)
    spec = np.abs(np.fft.rfft(fr, axis=1))[:, :dim]
    if spec.shape[1] < dim:
        spec = np.pad(spec, ((0, 0), (0, dim - spec.shape[1])))
    return np.log1p(spec).astype(np.float32)


def _build_audio_model(acfg, device):
    name = acfg["name"]
    if name == "xlsr":
        from transformers import Wav2Vec2Model
        m = Wav2Vec2Model.from_pretrained(acfg["checkpoint"])
    elif name == "w2v_bert":
        from transformers import Wav2Vec2BertModel
        m = Wav2Vec2BertModel.from_pretrained(acfg.get("checkpoint", "facebook/w2v-bert-2.0"))
    else:
        return None
    return m.to(device).eval()


@torch.no_grad()
def _extract_audio(df, cfg, prefix, device):
    e, acfg = cfg["encoders"], cfg["encoders"]["audio"]
    sr = e["sampling_rate"]
    n = len(df)
    offsets, lengths, pos = np.zeros(n, np.int64), np.zeros(n, np.int64), 0
    prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp = prefix.with_suffix(".f16.tmp")
    dim = 64
    if acfg["name"] == "dummy":
        with open(tmp, "wb") as f:
            for i, p in enumerate(df["audio_path"]):
                fr = _dummy_frames(prep_wave(load_wave(p, sr), e["audio_norm"]), dim)
                f.write(fr.astype(np.float16).tobytes())
                offsets[i], lengths[i], pos = pos, len(fr), pos + len(fr)
    else:
        model = _build_audio_model(acfg, device)
        half = bool(acfg.get("fp16_cache", True)) and str(device).startswith("cuda")
        if half:
            model.half()
        fe = None
        if acfg["name"] == "w2v_bert":
            from transformers import AutoFeatureExtractor
            fe = AutoFeatureExtractor.from_pretrained(acfg.get("checkpoint", "facebook/w2v-bert-2.0"))
        layer = acfg.get("layer", -1)
        order = np.argsort(df["duration"].fillna(0).values, kind="stable")
        paths = df["audio_path"].values[order].tolist()
        dl = torch.utils.data.DataLoader(_WavDS(paths, sr, e["audio_norm"]), batch_size=e["extract_batch_size"],
                                         shuffle=False, num_workers=e["num_workers"], collate_fn=_collate)
        use_mask = acfg["name"] == "w2v_bert" or getattr(model.config, "feat_extract_norm", "layer") == "layer"
        with open(tmp, "wb") as f:
            for b, (idx, x, m, lens) in enumerate(dl):
                if fe is not None:     # w2v-BERT 2.0 : fbank Seamless
                    feats = fe([x[j, :lens[j]].numpy() for j in range(len(idx))], sampling_rate=sr,
                               return_tensors="pt", padding=True)
                    inp = feats["input_features"].to(device)
                    am = feats["attention_mask"].to(device)
                    inp = inp.half() if half else inp
                    out = model(input_features=inp, attention_mask=am, output_hidden_states=layer != -1)
                    flen = am.sum(1).tolist()
                else:
                    xx = x.to(device)
                    xx = xx.half() if half else xx
                    out = model(xx, attention_mask=m.to(device) if use_mask else None,
                                output_hidden_states=layer != -1)
                    flen = model._get_feat_extract_output_lengths(lens).tolist()
                h = out.last_hidden_state if layer == -1 else out.hidden_states[layer]
                if not bool(torch.isfinite(h).all()):
                    raise RuntimeError(f"Features non finies (batch {b}) -- audio corrompu ?")
                for j, (i, L) in enumerate(zip(idx, flen)):
                    L = int(L)
                    f.write(h[j, :L].float().cpu().numpy().astype(np.float16).tobytes())
                    offsets[order[i]], lengths[order[i]], pos = pos, L, pos + L
                dim = h.shape[-1]
                if b % 50 == 0:
                    log.info("Extraction audio %d/%d", min((b + 1) * e["extract_batch_size"], n), n)
    np.savez(prefix.with_suffix(".npz"), offsets=offsets, lengths=lengths, dim=dim)
    tmp.replace(prefix.with_suffix(".f16"))
    log.info("Features audio : %s (%.2f Go)", prefix.with_suffix(".f16").name,
             prefix.with_suffix(".f16").stat().st_size / 1e9)


def get_audio_store(df, split, cfg, device):
    """FeatureStore du split (extrait une seule fois ; clé = liste exacte des fichiers + encodeur + prétraitement)."""
    e, a = cfg["encoders"], cfg["encoders"]["audio"]
    key = sha(a["name"], a.get("checkpoint"), a.get("layer"), e["audio_norm"], e["sampling_rate"],
              a.get("fp16_cache"), *df["audio_path"].tolist())
    prefix = cache_root(cfg) / "features" / f"{split}_{key}"
    if not (prefix.with_suffix(".npz").exists() and prefix.with_suffix(".f16").exists()):
        log.info("Extraction audio (%s, %d fichiers, device=%s)", split, len(df), device)
        _extract_audio(df, cfg, prefix, device)
    else:
        log.info("Features audio en cache : %s", prefix.name)
    return FeatureStore(prefix)


# ------------------------------------------------------------------ texte
class TextEncoder:
    """Encodeur texte gelé : vecteurs normalisés, bruts, jamais projetés. Cache disque + mémoire."""

    def __init__(self, cfg, device="cpu"):
        t = cfg["encoders"]["text"]
        self.name, self.ckpt, self.device = t["name"], t.get("checkpoint"), device
        self.dir = cache_root(cfg) / "text"
        self.dim = {"labse": 768, "bge_m3": 1024, "dummy": 128}[self.name]
        self._model = None
        self._mem = {}

    def _encode(self, texts):
        if self.name == "dummy":
            out = np.zeros((len(texts), self.dim), np.float32)
            for i, t in enumerate(texts):
                for j, w in enumerate(t.lower().split()):
                    h = int(sha(w, n=8), 16)
                    out[i, h % self.dim] += 1.0
                    out[i, (h // self.dim) % self.dim] += 0.5
                for j in range(len(t) - 2):
                    out[i, int(sha(t[j:j + 3], n=6), 16) % self.dim] += 0.25
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
            return out
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.ckpt, device=str(self.device))
        return self._model.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                                  show_progress_bar=False).astype(np.float32)

    def encode(self, texts):
        """(N, dim) float32 normalisé, aligné sur `texts` ; cache sur textes uniques."""
        texts = [str(t) for t in texts]
        uniq = sorted(set(texts) - set(self._mem))
        if uniq:
            f = self.dir / f"{self.name}_{sha(self.ckpt, *uniq)}.npz"
            if f.exists():
                z = np.load(f, allow_pickle=True)
                emb, keys = z["emb"], list(z["keys"])
            else:
                emb, keys = self._encode(uniq), uniq
                self.dir.mkdir(parents=True, exist_ok=True)
                np.savez(f, emb=emb, keys=np.array(keys, dtype=object))
            self._mem.update({k: v for k, v in zip(keys, emb)})
        return np.stack([self._mem[t] for t in texts]).astype(np.float32) if texts else np.zeros((0, self.dim), np.float32)
