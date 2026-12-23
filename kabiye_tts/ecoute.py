"""Test d'écoute en aveugle, avant contre après.

    python -m kabiye_tts.ecoute creer --avant resultats/avant --apres resultats/apres --sortie ecoute
    python -m kabiye_tts.ecoute analyser --cle ecoute/cle.csv --notes ecoute/notes.csv
"""
import argparse, csv, pathlib, random, shutil
from collections import defaultdict

import numpy as np

def creer(avant, apres, sortie, graine=42):
    avant, apres, sortie = map(pathlib.Path, (avant, apres, sortie))
    noms = sorted({f.name for f in avant.glob("*.wav")} & {f.name for f in apres.glob("*.wav")})
    if not noms:
        raise SystemExit("Aucun fichier commun aux deux dossiers.")
    essais = [(sysn, d / n, n) for n in noms for sysn, d in (("avant", avant), ("apres", apres))]
    random.Random(graine).shuffle(essais)
    (sortie / "audio").mkdir(parents=True, exist_ok=True)
    with open(sortie / "cle.csv", "w", newline="", encoding="utf-8") as k, \
         open(sortie / "notes.csv", "w", newline="", encoding="utf-8") as n:
        cle, notes = csv.writer(k), csv.writer(n)
        cle.writerow(["code", "systeme", "phrase"])
        notes.writerow(["auditeur", "code", "transcription", "naturel_1_5", "tons_1_5"])
        for i, (sysn, src, nom) in enumerate(essais, 1):
            code = f"A{i:03d}"
            shutil.copy(src, sortie / "audio" / f"{code}.wav")
            cle.writerow([code, sysn, nom])
            notes.writerow(["", code, "", "", ""])
    return len(essais)

def analyser(cle, notes, tirages=2000, graine=42):
    """Différence appariée (après - avant) par phrase, IC 95 % par bootstrap sur les phrases."""
    with open(cle, encoding="utf-8-sig", newline="") as fh:
        cles = {r["code"]: (r["systeme"], r["phrase"]) for r in csv.DictReader(fh)}
    with open(notes, encoding="utf-8-sig", newline="") as fh:
        rangees = list(csv.DictReader(fh))
    res, rng = {}, np.random.default_rng(graine)
    for critere in ("naturel_1_5", "tons_1_5"):
        v = defaultdict(lambda: defaultdict(list))
        for r in rangees:
            if (r.get(critere) or "").strip():
                note = float(r[critere])
                if not 1 <= note <= 5:
                    raise ValueError(f"Note hors de 1-5 : {note}")
                sysn, phrase = cles[r["code"]]
                v[phrase][sysn].append(note)
        paires = [(np.mean(s["avant"]), np.mean(s["apres"])) for s in v.values() if s["avant"] and s["apres"]]
        if not paires:
            continue
        m = np.array(paires)
        d = m[:, 1] - m[:, 0]
        boot = rng.choice(d, size=(tirages, len(d))).mean(axis=1)
        res[critere] = {"phrases": len(d), "avant": float(m[:, 0].mean()), "apres": float(m[:, 1].mean()),
                        "difference": float(d.mean()),
                        "ic95": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
    return res

def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("creer"); [c.add_argument(x, required=True) for x in ("--avant", "--apres", "--sortie")]
    an = s.add_parser("analyser"); [an.add_argument(x, required=True) for x in ("--cle", "--notes")]
    a = p.parse_args()
    if a.cmd == "creer":
        print(creer(a.avant, a.apres, a.sortie), "extraits à écouter")
    else:
        print(analyser(a.cle, a.notes) or "Aucune note exploitable.")

if __name__ == "__main__":
    main()
