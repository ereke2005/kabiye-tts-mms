import io, pathlib, tarfile, tempfile, unittest
from kabiye_tts import wilderness

class Tests(unittest.TestCase):
    def test_index(self):
        with tempfile.TemporaryDirectory() as d:
            chemin = pathlib.Path(d) / "x.tar.gz"
            with tarfile.open(chemin, "w:gz") as t:
                for nom, texte in (("X/X.segments", "c c_1 0 2\nc c_2 2 22\n"),
                                   ("X/X.scores", "c_1 5.0\nc_2 6.0\n")):
                    info = tarfile.TarInfo(nom); info.size = len(texte)
                    t.addfile(info, io.BytesIO(texte.encode()))
            r = wilderness.resumer(wilderness.lire(chemin))
            self.assertEqual(r["segments"], 2)
            self.assertEqual(r["part_dans_les_bornes"], 0.5)
