from collections import Counter
import re
import unicodedata

from .dataset_io import read_jsonl, stable_hash


DIRECTIONS = {
    r"\bleft\b": r"\btrái\b",
    r"\bright\b": r"\bphải\b",
    r"\b(?:above|upper|top)\b": r"\btrên\b",
    r"\b(?:below|lower|bottom)\b": r"\bdưới\b",
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def translation_key(source, context):
    return stable_hash(source, context)


def translation_issues(source, target):
    if not isinstance(target, str) or not target.strip():
        return ["empty_translation"]
    issues = []
    literals = re.findall(r'["“]([^"”]+)["”]|`([^`]+)`', source)
    references = [quoted or code for quoted, code in literals]
    references.extend(re.findall(
        r"\b(?:[\w.-]+\.(?:csv|pdf|docx?|xlsx?|png|json|zip|txt)|"
        r"(?:Ctrl|Alt|Shift|Cmd|Command)(?:\s*\+\s*[A-Za-z0-9]+)+)\b",
        source, re.IGNORECASE,
    ))
    if any(reference not in target for reference in references):
        issues.append("changed_literal")
    numbers = r"(?<!\d)\d+(?:[.,]\d+)*(?!\d)"
    if Counter(re.findall(numbers, source)) != Counter(re.findall(numbers, target)):
        issues.append("changed_numbers")
    # Ignore uses such as “right-click” and left/right mouse buttons.
    spatial_source = re.sub(r"\b(?:left|right)[ -](?:click|mouse)\b", "", normalized(source))
    if any(re.search(english, spatial_source) and not re.search(vietnamese, normalized(target))
           for english, vietnamese in DIRECTIONS.items()):
        issues.append("direction_review")
    return issues


def load_translations(path):
    entries = {}
    if path is None:
        return entries
    for entry in read_jsonl(path):
        key = entry["translation_key"]
        if not entry["translator_version"].strip() or not entry["prompt_version"].strip():
            raise ValueError(f"Missing translation provenance for {key}")
        status = entry.get("status", "unreviewed")
        if status not in {"unreviewed", "approved", "rejected"}:
            raise ValueError(f"Invalid translation status for {key}: {status}")
        entries[key] = entry
    return entries
