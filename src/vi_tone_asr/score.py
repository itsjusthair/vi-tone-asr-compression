"""Compare a model's output with the reference and label each difference."""

from dataclasses import dataclass
from functools import cache

from vi_tone_asr.syllable import parse

# Pairs that many speakers pronounce the same, such as "nghỉ" and "nghĩ" in the
# South. The audio can't settle the spelling, so these errors are labelled and
# the results are reported with and without them.
REGIONAL_TONES = {"hoi", "nga"}
REGIONAL_ONSETS = ({"d", "gi"}, {"s", "x"}, {"tr", "ch"})

# Alignment cost: fewest errors first, then the most similar pairs of words.
ERROR = 10_000
GAP = ERROR + 2

# A repeated stretch this long is a stuck model. Chosen on the validation split.
LOOP_WORDS = 20


@dataclass(frozen=True)
class Edit:
    """One difference.

    `kind` is "insert", "delete", "foreign" (either word isn't a Vietnamese
    syllable), or the parts that differ, such as "tone" or "onset+tone".
    """

    kind: str
    ref: str | None
    hyp: str | None

    @property
    def regional(self) -> bool:
        """True for a tone-only or onset-only error between merged sounds."""
        if self.kind not in ("tone", "onset"):
            return False
        ref, hyp = parse(self.ref), parse(self.hyp)
        if self.kind == "tone":
            return {ref.tone, hyp.tone} == REGIONAL_TONES
        return {ref.onset, hyp.onset} in REGIONAL_ONSETS


@cache
def difference(ref: str, hyp: str) -> str | None:
    """Name the parts that differ, or None if both words sound the same."""
    if ref == hyp:
        return None
    a, b = parse(ref), parse(hyp)
    if a is None or b is None:
        return "foreign"
    parts = ("onset", "rime", "tone")
    return "+".join(p for p in parts if getattr(a, p) != getattr(b, p)) or None


@cache
def pair_cost(ref: str, hyp: str) -> int:
    kind = difference(ref, hyp)
    if kind is None:
        return 0
    return ERROR + (3 if kind == "foreign" else kind.count("+") + 1)


def compare(ref: list[str], hyp: list[str]) -> list[Edit]:
    """Align two lists of words from `normalize` and return their differences."""
    # cost[i][j] is the cheapest way to turn the first i words of ref into the
    # first j words of hyp.
    cost = [[j * GAP for j in range(len(hyp) + 1)]]
    for i, r in enumerate(ref, start=1):
        above, row = cost[-1], [i * GAP]
        for j, h in enumerate(hyp, start=1):
            pair = above[j - 1] + pair_cost(r, h)
            row.append(min(pair, above[j] + GAP, row[-1] + GAP))
        cost.append(row)

    edits = []
    i, j = len(ref), len(hyp)
    while i or j:
        if (
            i
            and j
            and cost[i][j] == cost[i - 1][j - 1] + pair_cost(ref[i - 1], hyp[j - 1])
        ):
            i, j = i - 1, j - 1
            if kind := difference(ref[i], hyp[j]):
                edits.append(Edit(kind, ref[i], hyp[j]))
        elif i and cost[i][j] == cost[i - 1][j] + GAP:
            i -= 1
            edits.append(Edit("delete", ref[i], None))
        else:
            j -= 1
            edits.append(Edit("insert", None, hyp[j]))
    return edits[::-1]


def longest_repeat(words: list[str]) -> int:
    """Count the words in the longest stretch that is one phrase said again and again."""
    longest = 0
    for size in range(1, len(words) // 2 + 1):
        matches = 0
        for word, later in zip(words, words[size:]):
            matches = matches + 1 if word == later else 0
            if matches >= size:
                longest = max(longest, matches + size)
    return longest


def has_loop(hyp: list[str]) -> bool:
    """True if the model got stuck, not if a speaker just said "cái cái cái"."""
    return longest_repeat(hyp) >= LOOP_WORDS
