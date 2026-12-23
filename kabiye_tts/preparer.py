"""Prépare un corpus « audiofolder » 16 kHz mono à partir d'un fichier par phrase.

    python -m kabiye_tts.preparer --phrases data_templates/phrases.csv --audio brut/v1 --sortie data
"""
import argparse, csv, hashlib, json, pathlib, shutil, unicodedata
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .texte import normaliser

FREQUENCE = 16000

def lire_wav(chemin):
    f, y = wavfile.read(chemin)
    if y.dtype.kind == "i":
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max)
    elif y.dtype.kind == "u":
        y = (y.astype(np.float32) - 128) / 128
    else:
        y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if f != FREQUENCE:
        g = gcd(f, FREQUENCE)
        y = resample_poly(y, FREQUENCE // g, f // g)
    return y

def couper_silences(y, seuil_db=-35, marge=0.1):
    """Retire le silence au début et à la fin (seuil relatif au pic)."""
    if not len(y) or np.abs(y).max() == 0:
        return y[:0]
    fort = np.flatnonzero(np.abs(y) > np.abs(y).max() * 10 ** (seuil_db / 20))
    m = int(marge * FREQUENCE)
    return y[max(fort[0] - m, 0): fort[-1] + m + 1]

def partition(texte, part_test=15):
    """Stable : une même phrase reste toujours du même côté, même si le corpus grandit."""
    # La ponctuation et la casse ne doivent pas séparer deux copies d'une même phrase.
    cle = "".join(c for c in texte.lower() if not unicodedata.category(c).startswith("P"))
    h = int(hashlib.sha1(" ".join(cle.split()).encode("utf-8")).hexdigest(), 16)
    return "test" if h % 100 < part_test else "train"

def preparer(phrases, audio, sortie):
    audio, sortie = pathlib.Path(audio), pathlib.Path(sortie)
    lignes = {"train": [], "test": []}
    rejets, durees = [], {"train": 0.0, "test": 0.0}
    with open(phrases, encoding="utf-8-sig", newline="") as fh:
        rangees = list(csv.DictReader(fh))
    for part in lignes:  # évite de garder d'anciens fichiers
        shutil.rmtree(sortie / part, ignore_errors=True)
    vus = set()
    for r in rangees:
        ident, texte = r["id"], normaliser(r.get("texte_kbp", ""))
        if ident in vus:
            rejets.append((ident, "identifiant en double")); continue
        vus.add(ident)
        src = audio / f"{ident}.wav"
        if not texte:
            rejets.append((ident, "texte kabiyè vide")); continue
        if any(c.isdigit() for c in texte):
            rejets.append((ident, "chiffres à écrire en toutes lettres")); continue
        if not src.exists():
            rejets.append((ident, "audio absent")); continue
        brut = lire_wav(src)
        sature = len(brut) and np.mean(np.abs(brut) >= 0.999) > 0.001
        y = couper_silences(brut)
        duree = len(y) / FREQUENCE
        if sature:
            rejets.append((ident, "audio saturé")); continue
        if not 1 <= duree <= 15:
            rejets.append((ident, f"durée {duree:.1f} s hors de 1-15 s")); continue
        part = partition(texte)
        (sortie / part).mkdir(parents=True, exist_ok=True)
        wavfile.write(sortie / part / f"{ident}.wav", FREQUENCE,
                      (np.clip(y, -1, 1) * 32767).astype(np.int16))
        lignes[part].append({"file_name": f"{ident}.wav", "text": texte})
        durees[part] += duree
    for part, ls in lignes.items():
        if ls:
            with open(sortie / part / "metadata.csv", "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, ["file_name", "text"]); w.writeheader(); w.writerows(ls)
    bilan = {"clips": {k: len(v) for k, v in lignes.items()},
             "minutes": {k: round(v / 60, 2) for k, v in durees.items()},
             "rejets": rejets}
    sortie.mkdir(parents=True, exist_ok=True)
    (sortie / "bilan.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    return bilan

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phrases", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--sortie", default="data")
    b = preparer(**vars(p.parse_args()))
    print(json.dumps(b, ensure_ascii=False, indent=2))
    if not all(b["clips"].values()):
        raise SystemExit("Il faut au moins un clip dans train ET dans test : ajoutez des phrases.")

if __name__ == "__main__":
    main()
