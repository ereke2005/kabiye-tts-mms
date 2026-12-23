"""Résume l'index d'alignement CMU Wilderness (KBPRCV.tar.gz), sans audio ni texte.

    python -m kabiye_tts.wilderness chemin/KBPRCV.tar.gz

Sert de référence (durées, scores). À ne pas mélanger au corpus local.
"""
import argparse, json, statistics, tarfile

def lire(archive):
    """Retourne [(identifiant, durée en s, score)] sans extraire l'archive sur le disque."""
    with tarfile.open(archive) as t:
        def lignes(suffixe):
            nom = next(n for n in t.getnames() if n.endswith(suffixe))
            return [l.split() for l in t.extractfile(nom).read().decode("utf-8").splitlines() if l.strip()]
        scores = {i: float(s) for i, s in lignes(".scores")}
        return [(i, float(fin) - float(debut), scores[i]) for _, i, debut, fin in lignes(".segments")]

def resumer(segments, mini=1, maxi=15):
    if not segments:
        raise ValueError("Aucun segment.")
    durees = [d for _, d, _ in segments]
    return {"segments": len(segments),
            "heures": round(sum(durees) / 3600, 2),
            "duree_mediane_s": round(statistics.median(durees), 2),
            "part_dans_les_bornes": round(sum(mini <= d <= maxi for d in durees) / len(durees), 4),
            "score_median": round(statistics.median(s for _, _, s in segments), 3)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    print(json.dumps(resumer(lire(p.parse_args().archive)), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
