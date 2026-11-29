"""Prétraitement du texte français pour la recherche lexicale (BM25)."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import Stemmer

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

FRENCH_STOPWORDS = frozenset(
    """
    a ai aie aient aies ait alors as au aucun aucune aupres auquel aura aurai auraient aurais aurait
    auras aurez auriez aurions aurons auront aussi autre aux auxquelles auxquels avaient avais avait
    avant avec avez aviez avions avoir avons ayant ayez ayons c ca car ce ceci cela celle celles celui
    cependant ces cet cette ceux chaque ci comme comment d dans de des desquelles desquels dont du
    duquel elle elles en encore entre es est et etaient etais etait etant ete etes etiez etions etre
    eu eue eues eurent eus eusse eut eux fait faut furent fus fut j je jusqu l la laquelle le lequel
    les lesquelles lesquels leur leurs lors lui m ma mais me meme memes mes moi mon n ne ni nos notre
    nous on ont ou par parce pas peu peut plus pour pourquoi qu quand que quel quelle quelles quels qui
    quoi s sa sans se sera serai seraient serais serait seras serez seriez serions serons seront ses
    si sien soi soit sommes son sont sous suis sur t ta te tes toi ton tous tout toute toutes tu un une
    vos votre vous y
    """.split()
)


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def _stemmer() -> Stemmer.Stemmer:
    return Stemmer.Stemmer("french")


def tokenize(text: str, stem: bool = True) -> list[str]:
    """Minuscules, découpage en mots, suppression des mots vides, racinisation, puis sans accents.

    La racinisation se fait avant la suppression des accents, car l'algorithme Snowball
    français s'appuie sur eux.
    """
    words = _TOKEN_RE.findall(text.lower())
    words = [w for w in words if len(w) > 1 and strip_accents(w) not in FRENCH_STOPWORDS]
    if stem:
        words = _stemmer().stemWords(words)
    return [strip_accents(w) for w in words]
