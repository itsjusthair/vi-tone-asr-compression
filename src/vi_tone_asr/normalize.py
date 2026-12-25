"""Turn a transcript into comparable words: Unicode, case and punctuation."""

import re
import unicodedata

# A run of letters and digits. Everything else, brackets included, separates words.
WORD = re.compile(r"[^\W_]+")


def normalize(text: str) -> list[str]:
    """Split text into lower-case NFC words.

    Words inside brackets are kept and treated like any others. Digits are left
    as written, so "Covid-19" becomes ["covid", "19"].
    """
    return WORD.findall(unicodedata.normalize("NFC", text.lower()))
