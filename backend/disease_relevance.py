# ================================================================
# backend\disease_relevance.py
# Fixes a real retrieval defect found by running the app: a diagnosis of
# Tomato Early blight returned treatment text written for Tomato LATE
# blight.
#
# Why it happened: the reranker scores "tomato fungicide treatment
# dosage" prose highly regardless of WHICH tomato disease it discusses,
# and this knowledge base has far more late-blight material than
# early-blight material. The top-ranked passage for an early-blight
# query was purely about late blight, so the LLM -- correctly answering
# from the context it was given -- produced late-blight advice.
#
# The fix here is deliberately deterministic rather than another model
# call, matching treatment_facts.py: derive the target disease's names
# and its SIBLING diseases (other diseases of the same crop, taken from
# the model's own class list -- no hand-maintained table to drift), then
# drop passages that name a sibling disease while never naming the
# target.
#
# Known residual limitation (documented, not hidden): a passage that
# discusses a sibling disease WITHOUT naming it -- e.g. a results table
# inside a late-blight paper that only says "fungicide yield increase"
# -- is not detectable this way and is kept as "neutral". This narrows
# the failure, it does not eliminate it.
# ================================================================
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

ON_TARGET = "on_target"
OFF_TARGET = "off_target"
NEUTRAL = "neutral"


@dataclass
class RelevanceReport:
    kept: List[int] = field(default_factory=list)      # indices kept, on-target first then neutral
    dropped: List[int] = field(default_factory=list)   # indices dropped as off-target
    labels: List[str] = field(default_factory=list)    # per-index label, original order


def crop_of(class_name: str) -> str:
    """'Tomato___Early_blight' -> 'Tomato'."""
    return class_name.split("___")[0]


def disease_aliases(class_name: str) -> List[str]:
    """
    Searchable name phrases for a PlantVillage class.

    'Tomato___Early_blight'                    -> ['early blight']
    'Orange___Haunglongbing_(Citrus_greening)' -> ['haunglongbing citrus greening',
                                                   'haunglongbing', 'citrus greening']
    'Tomato___Spider_mites Two-spotted_spider_mite'
                                               -> ['spider mites two-spotted spider mite', ...]
    Healthy classes have no disease name, so they return [].
    """
    if "___" not in class_name:
        return []
    raw = class_name.split("___", 1)[1]
    if "healthy" in raw.lower():
        return []

    text = raw.replace("_", " ").strip()
    aliases = set()

    # Whole phrase with parentheses stripped, e.g. "Haunglongbing (Citrus greening)"
    whole = re.sub(r"[()]", " ", text)
    whole = re.sub(r"\s+", " ", whole).strip().lower()
    if whole:
        aliases.add(whole)

    # Each parenthetical is also a standalone name farmers/docs may use
    for inner in re.findall(r"\(([^)]*)\)", text):
        inner = re.sub(r"\s+", " ", inner).strip().lower()
        if inner:
            aliases.add(inner)

    # The part before the first parenthesis, e.g. "Haunglongbing"
    outer = re.sub(r"\([^)]*\)", " ", text)
    outer = re.sub(r"\s+", " ", outer).strip().lower()
    if outer:
        aliases.add(outer)

    return sorted(aliases)


def _mentions(text: str, alias: str) -> bool:
    """
    Whole-phrase, whitespace-tolerant, case-insensitive match.

    Whitespace tolerance matters: PDF text extraction produces things like
    "Early Blight &\nlight blight" and "Mancozeb35%SC\nTomato Early blight&".
    Word boundaries keep 'early blight' from matching inside a longer token.
    """
    pattern = r"\b" + r"\s+".join(re.escape(w) for w in alias.split()) + r"\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _mentions_any(text: str, aliases: Iterable[str]) -> bool:
    return any(_mentions(text, a) for a in aliases)


def sibling_aliases(class_name: str, all_classes: Sequence[str]) -> List[str]:
    """
    Name phrases of OTHER diseases affecting the same crop.

    Only same-crop siblings are used: a passage about grape black rot is
    not what makes tomato early-blight advice wrong, but a passage about
    tomato late blight is -- and same-crop confusions are exactly what
    the reranker conflates, since they share crop, chemistry and phrasing.
    """
    crop = crop_of(class_name)
    target = set(disease_aliases(class_name))
    out = set()
    for other in all_classes:
        if other == class_name or crop_of(other) != crop:
            continue
        for alias in disease_aliases(other):
            if alias not in target:
                out.add(alias)
    return sorted(out)


def classify_passage(text: str, target: Sequence[str], siblings: Sequence[str]) -> str:
    """
    ON_TARGET  : names the target disease (even if it also names a sibling,
                 e.g. a combined "Early blight & Late blight" dosage row --
                 that row genuinely covers the target).
    OFF_TARGET : names a sibling disease and never the target.
    NEUTRAL    : names neither.
    """
    if target and _mentions_any(text, target):
        return ON_TARGET
    if siblings and _mentions_any(text, siblings):
        return OFF_TARGET
    return NEUTRAL


def filter_passages(texts: Sequence[str], class_name: str, all_classes: Sequence[str]) -> RelevanceReport:
    """
    Drop off-target passages and put on-target ones first.

    Ordering within each group preserves the reranker's own ordering, so
    this only ever removes wrong-disease material and promotes clearly
    right-disease material -- it never invents a new relevance signal.

    Healthy classes and classes with no same-crop siblings are pass-through:
    there is no sibling to confuse them with, so filtering could only do harm.
    """
    target = disease_aliases(class_name)
    siblings = sibling_aliases(class_name, all_classes)

    report = RelevanceReport()
    if not target or not siblings:
        report.kept = list(range(len(texts)))
        report.labels = [NEUTRAL] * len(texts)
        return report

    on_target, neutral = [], []
    for i, text in enumerate(texts):
        label = classify_passage(text, target, siblings)
        report.labels.append(label)
        if label == ON_TARGET:
            on_target.append(i)
        elif label == NEUTRAL:
            neutral.append(i)
        else:
            report.dropped.append(i)

    report.kept = on_target + neutral
    return report
