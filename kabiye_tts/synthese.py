"""Synthèse avec MMS (avant ou après affinage).

    python -m kabiye_tts.synthese --texte "..." --sortie essai.wav
    python -m kabiye_tts.synthese --csv data/test/metadata.csv --modele modele_kbp --sortie resultats/apres
"""
import argparse, csv, pathlib

import numpy as np
from scipy.io import wavfile

from .texte import inconnus, normaliser

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modele", default="facebook/mms-tts-kbp")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--texte")
    g.add_argument("--csv", help="metadata.csv (colonnes file_name,text)")
    p.add_argument("--sortie", required=True)
    p.add_argument("--graine", type=int, default=42)
    a = p.parse_args()

    import torch
    from transformers import AutoTokenizer, VitsModel
    tok = AutoTokenizer.from_pretrained(a.modele)
    modele = VitsModel.from_pretrained(a.modele).eval()
    if getattr(tok, "is_uroman", False):
        raise SystemExit("Ce tokeniseur demande uroman : voir la documentation de la recette.")

    if a.texte:
        travaux = [(pathlib.Path(a.sortie), a.texte)]
    else:
        with open(a.csv, encoding="utf-8-sig", newline="") as fh:
            travaux = [(pathlib.Path(a.sortie) / r["file_name"], r["text"]) for r in csv.DictReader(fh)]

    manquants = set()
    for chemin, texte in travaux:
        manquants |= inconnus(texte, tok.get_vocab())
        torch.manual_seed(a.graine)  # VITS est stochastique
        with torch.no_grad():
            y = modele(**tok(normaliser(texte), return_tensors="pt")).waveform[0].numpy()
        chemin.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(chemin, modele.config.sampling_rate, (np.clip(y, -1, 1) * 32767).astype(np.int16))
        print("écrit", chemin)
    if manquants:
        print("ATTENTION, caractères absents du vocabulaire :", sorted(manquants))

if __name__ == "__main__":
    main()
