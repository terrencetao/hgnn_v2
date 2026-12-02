"""asr.py -- transcriptions Whisper avec cache disque (une fois par audio et par réglage).

Robustesse : les audios sont tronqués à 30 s (fenêtre de Whisper ; au-delà, le pipeline HF passe en mode « long-form » et
ses éléments n'ont plus les mêmes clés, ce qui fait planter le batch) ; si un batch échoue quand même sur les clés, on
retombe sur un audio à la fois ; l'avancement est sauvegardé (fichier .partial.json) et repris après un plantage."""
import json

from .config import cache_root, log, sha

WINDOW_S = 30


def transcribe(df, cfg, device):
    w = cfg["inference"]["whisper"]
    key = sha(w["model"], w.get("language"), *df["audio_path"].tolist())
    f = cache_root(cfg) / "whisper" / f"asr_{key}.json"
    part = f.with_suffix(".partial.json")
    if w.get("cache", True) and f.exists():
        return json.load(open(f, encoding="utf-8"))
    paths = df["audio_path"].tolist()
    if w["model"] == "oracle_noisy":          # test hors-ligne : texte de référence légèrement altéré
        hyps = [t[:-1] if len(t) > 3 else t for t in df["text"].tolist()]
    else:
        import torch
        from transformers import pipeline
        from .features import load_wave
        sr = cfg["encoders"]["sampling_rate"]
        pipe = pipeline("automatic-speech-recognition", model=w["model"], device=0 if str(device).startswith("cuda") else -1,
                        torch_dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)
        gen = {"language": w["language"]} if w.get("language") else {}
        bs = w.get("batch_size", 8)
        hyps = []
        if w.get("cache", True) and part.exists():
            hyps = json.load(open(part, encoding="utf-8"))[:len(paths)]
            log.info("Whisper : reprise à %d/%d (sauvegarde partielle)", len(hyps), len(paths))
        for i, s in enumerate(range(len(hyps), len(paths), bs)):
            batch = [{"raw": load_wave(p, sr)[:WINDOW_S * sr], "sampling_rate": sr} for p in paths[s:s + bs]]
            try:
                out = pipe(batch, generate_kwargs=gen, batch_size=bs)
            except ValueError as e:              # clés différentes dans le batch : un audio à la fois
                log.warning("Whisper : batch %d refusé (%s) ; traitement un par un", s // bs, str(e)[:80])
                out = [pipe(b, generate_kwargs=gen) for b in batch]
            hyps += [o["text"].strip() for o in out]
            if i % 20 == 0:
                log.info("Whisper %d/%d", min(s + bs, len(paths)), len(paths))
                if w.get("cache", True):
                    part.parent.mkdir(parents=True, exist_ok=True)
                    json.dump(hyps, open(part, "w", encoding="utf-8"), ensure_ascii=False)
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(hyps, open(f, "w", encoding="utf-8"), ensure_ascii=False)
    if part.exists():
        part.unlink()
    return hyps
