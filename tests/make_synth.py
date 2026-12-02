"""Données synthétiques : phrases = suites de mots ; chaque mot = un ton ; 2 langues, 2 locuteurs par texte."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

SR = 16000


def tone(freqs, rng, dur=0.25):
    t = np.arange(int(SR * dur)) / SR
    w = np.concatenate([np.sin(2 * np.pi * f * t) * (0.5 + 0.1 * rng.random()) for f in freqs])
    return (w + 0.02 * rng.standard_normal(len(w))).astype(np.float32)


def make(root, n_train=40, n_valid=10, n_test=10, seed=0):
    root = Path(root)
    (root / "wav").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    V = 30
    freq = {("en", i): 200 + 90 * i for i in range(V)}
    freq.update({("fr", i): 230 + 90 * i for i in range(V)})
    pid = 0
    out = {}
    for split, n in (("train", n_train), ("valid", n_valid), ("test", n_test)):
        rows = []
        for _ in range(n):
            words = rng.choice(V, size=rng.integers(3, 6), replace=False)
            pid += 1
            for lang, pre in (("en", "w"), ("fr", "x")):
                text = " ".join(f"{pre}{i}" for i in words)
                for spk in range(2):
                    p = root / "wav" / f"{split}_{pid}_{lang}_{spk}.wav"
                    wavfile.write(p, SR, (tone([freq[(lang, i)] for i in words], rng) * 20000).astype(np.int16))
                    rows.append(dict(audio_path=str(p), text=text, lang=lang, parallel_id=f"s{pid}"))
        df = pd.DataFrame(rows)
        df.to_csv(root / f"{split}.csv", index=False)
        out[split] = str(root / f"{split}.csv")
    return out


if __name__ == "__main__":
    print(make(sys.argv[1]))
