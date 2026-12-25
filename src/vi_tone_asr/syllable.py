"""Split a written Vietnamese syllable into onset, rime and tone."""

import re
import unicodedata
from dataclasses import dataclass

TONE_MARKS = {
    "\u0300": "huyen",
    "\u0301": "sac",
    "\u0303": "nga",
    "\u0309": "hoi",
    "\u0323": "nang",
}

# Longer onsets come first, so "nghi" matches "ngh" and not "ng".
ONSET = re.compile(r"ngh|ch|gh|gi|kh|ng|nh|ph|qu|th|tr|[bcdđghklmnprstvx]|")

# Spellings that never change the sound. Pairs that merge only in some regions,
# such as s/x, tr/ch and d/gi, stay distinct.
SAME_ONSET = {"k": "c", "gh": "g", "ngh": "ng"}
SAME_RIME = {"y": "i", "ăk": "ăc"}

RIMES = frozenset(
    """
    a ac ach ai am an ang anh ao ap at au ay
    ă ăc ăm ăn ăng ăp ăt
    â âc âm ân âng âp ât âu ây
    e ec em en eng eo ep et
    ê êch êm ên ênh êp êt êu
    i ich im in inh ip it iu ia iêc iêm iên iêng iêp iêt iêu
    o oc oi om on ong op ot ooc oong
    oa oac oach oai oam oan oang oanh oao oap oat oay
    oăc oăm oăn oăng oăt oe oen oeo oet
    ô ôc ôi ôm ôn ông ôp ôt
    ơ ơi ơm ơn ơp ơt
    u uc ui um un ung up ut ua uôc uôi uôm uôn uông uôt
    uân uâng uât uây uê uêch uênh uơ
    uy uya uych uyên uyêt uyn uynh uyt uyu
    ư ưa ưc ưi ưm ưn ưng ưt ưu ươc ươi ươm ươn ương ươp ươt ươu
    """.split()  # noqa: SIM905
)


@dataclass(frozen=True)
class Syllable:
    onset: str  # "" if there is none / âm đầu 
    rime: str # vần
    tone: str  # dấu: ngang, huyền, sắc, hỏi, ngã or nặng


def parse(word: str) -> Syllable | None:
    """Parse one word from `normalize`, or return None if it isn't Vietnamese.

    A foreign word that happens to be spelled like a syllable still parses.
    """
    letters = unicodedata.normalize("NFD", word)
    tones = [TONE_MARKS[c] for c in letters if c in TONE_MARKS]
    if len(tones) > 1:
        return None
    tone = tones[0] if tones else "ngang"

    bare = unicodedata.normalize(
        "NFC", "".join(c for c in letters if c not in TONE_MARKS)
    )
    onset = ONSET.match(bare).group()
    rime = bare[len(onset) :]

    # The "i" of "gi" also belongs to the rime in "gì", "gìn" and "giếng".
    if onset == "gi" and rime[:1] not in tuple("aăâeoôơuư"):
        rime = "i" + rime
    # "quýt" is "qu" + "it" and "yêu" is "iêu", but "quay" keeps its "y".
    if rime.startswith("yê") or (onset == "qu" and rime.startswith("y")):
        rime = "i" + rime[1:]
    onset = SAME_ONSET.get(onset, onset)
    rime = SAME_RIME.get(rime, rime)

    if rime not in RIMES:
        return None
    if rime.endswith(("p", "t", "c", "ch")) and tone not in ("sac", "nang"):
        return None
    return Syllable(onset, rime, tone)
