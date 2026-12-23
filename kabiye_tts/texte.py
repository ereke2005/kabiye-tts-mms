"""Normalisation du texte kabiyè. Les diacritiques de ton sont conservés."""
import unicodedata

# Caractères visuellement proches trouvés à la place des lettres latines.
CONFUSABLES = str.maketrans({"\u03c5": "\u028b", "\u03a5": "\u01b2"})

def normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFC", (texte or "").strip()).translate(CONFUSABLES)
    return " ".join(texte.split())

def inconnus(texte: str, vocabulaire) -> set:
    """Caractères que le tokeniseur ignorerait (après mise en minuscules)."""
    return {c for c in normaliser(texte).lower() if c != " " and c not in vocabulaire}
