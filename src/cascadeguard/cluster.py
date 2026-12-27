"""Group the small model's sampled answers that mean the same thing.

ponytail: exact match on normalized text (numbers for GSM8K). Add NLI entailment (DeBERTa) only
if the cache shows many near-duplicate answers split across clusters.
"""
import re

from .label import MC, norm


def key(answer: str, dataset: str) -> str:
    if dataset == "gsm8k":
        nums = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        return str(float(nums[-1])) if nums else ""
    if dataset in MC:
        m = re.search(r"\b([ABCD])\b", answer.upper() if len(answer) < 4 else answer)
        return m.group(1) if m else ""
    return norm(answer)


def cluster(samples: list[str], dataset: str) -> list[list[int]]:
    """Clusters as lists of sample indices, largest first."""
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault(key(s, dataset), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def majority_answer(samples: list[str], clusters: list[list[int]]) -> str:
    return samples[clusters[0][0]]
