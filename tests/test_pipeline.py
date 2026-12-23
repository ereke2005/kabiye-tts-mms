import csv, pathlib, tempfile, unittest
import numpy as np
from scipy.io import wavfile
from kabiye_tts import ecoute, preparer
from kabiye_tts.texte import inconnus, normaliser

def son(chemin, secondes=2.0, f=44100):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    y = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(secondes * f)) / f)
    y = np.concatenate([np.zeros(f // 2), y, np.zeros(f // 2)])
    wavfile.write(chemin, f, (y * 32767).astype(np.int16))

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.d = pathlib.Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()

    def test_texte(self):
        self.assertEqual(normaliser("  a \u03c5  b "), "a \u028b b")
        self.assertEqual(normaliser("e\u0301"), "\u00e9")
        self.assertEqual(inconnus("Ab z", {"a", "b"}), {"z"})

    def test_preparation(self):
        textes = [f"essai {'a' * i}" for i in range(1, 41)] + ["essai 2", ""]
        with open(self.d / "p.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["id", "texte_kbp"])
            for i, t in enumerate(textes):
                w.writerow([i, t]); son(self.d / "brut" / f"{i}.wav")
        b = preparer.preparer(self.d / "p.csv", self.d / "brut", self.d / "data")
        self.assertEqual(sum(b["clips"].values()), 40)
        self.assertEqual(len(b["rejets"]), 2)
        self.assertTrue(all(b["clips"].values()))
        f, y = wavfile.read(next((self.d / "data" / "train").glob("*.wav")))
        self.assertEqual(f, 16000)
        self.assertAlmostEqual(len(y) / f, 2.2, delta=0.1)

    def test_ecoute(self):
        for s in ("avant", "apres"):
            for i in range(3):
                son(self.d / s / f"{i}.wav")
        self.assertEqual(ecoute.creer(self.d / "avant", self.d / "apres", self.d / "e"), 6)
        cle = {r["code"]: r["systeme"] for r in csv.DictReader((self.d / "e/cle.csv").read_text().splitlines())}
        with open(self.d / "n.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["auditeur", "code", "transcription", "naturel_1_5", "tons_1_5"])
            for c, s in cle.items():
                w.writerow(["x", c, "", 4 if s == "apres" else 3, ""])
        r = ecoute.analyser(self.d / "e/cle.csv", self.d / "n.csv")
        self.assertEqual(r["naturel_1_5"]["difference"], 1.0)
        self.assertNotIn("tons_1_5", r)

if __name__ == "__main__":
    unittest.main()
