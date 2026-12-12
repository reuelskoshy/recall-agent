"""Deterministic claims check (Hard Rule 3): a draft may only state facts that
exist in the profile, plus a few public facts about the company from the one
listing it is written for.

Five kinds of checkable token are pulled out of the draft and each must be found
in an allowed source:

number      every number ("520", "8.53", "40%", "3 years", "two"): in the
            profile, or in the listing when the sentence is not about the
            candidate (no I / my / me).
date        a month and year ("June 2025"): a profile entry's start or end
            month, or listing text in a sentence not about the candidate.
technology  a known tool name (tech_lexicon.txt, the profile's skills and the
            listing's technologies): a profile skill, in the profile text, or in
            the listing when the sentence is not about the candidate, so
            "you use Kafka" passes and "I use Kafka" does not.
name        a capitalised name (an employer, university, product): in the
            profile text or the listing.
link        a URL or email address: in the profile or the listing.

What it cannot catch, by design: a qualitative claim with no checkable token
("I led the team"), and a single capitalised word at the start of a sentence
(it cannot be told apart from an ordinary word without a dictionary), unless
it is an acronym. The prompt only contains profile facts, and every draft is
reviewed by the candidate before anything is sent (Hard Rule 1).
"""

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.jobs.profile import ProfileFacts
from app.jobs.scoring import canonical_tech, tech_matches

LEXICON_PATH = Path(__file__).with_name("tech_lexicon.txt")

MONTHS = {
    name: i
    for i, names in enumerate(
        (
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
NUMBER_WORDS = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "twenty": "20",
    "thirty": "30",
    "fifty": "50",
    "hundred": "100",
    "thousand": "1000",
}
# Capitalised words that are not names: greetings, sign-offs, roles, calendar words.
COMMON_CAPITALISED = frozenset(
    (
        "i",
        "i'm",
        "i've",
        "i'd",
        "i'll",
        "hi",
        "hello",
        "hey",
        "dear",
        "thanks",
        "thank",
        "best",
        "regards",
        "sincerely",
        "cheers",
        "warm",
        "warmly",
        "kind",
        "team",
        "hiring",
        "manager",
        "managers",
        "recruiter",
        "recruiting",
        "talent",
        "subject",
        "re",
        "mr",
        "mrs",
        "ms",
        "dr",
        "sir",
        "madam",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "english",
        "hindi",
        "q",
        "a",
    )
) | frozenset(MONTHS)

_URL = re.compile(
    r"\b(?:https?://|www\.)[^\s<>()\"']+"
    r"|\b[\w.-]+\.(?:com|io|ai|dev|org|in)/[^\s<>()\"']*"
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# Curly quotes become straight ones before anything else is matched.
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_FIRST_PERSON = re.compile(r"\b(?:I|I['](?:m|ve|d|ll)|[Mm]e|[Mm]y|[Mm]ine|[Mm]yself)\b")
_MONTH_YEAR = re.compile(
    r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")
_NUMBER_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)
_CAPITALISED_RUN = re.compile(r"[A-Z][\w&'.-]*(?:[ \t]+[A-Z][\w&'.-]*)*")
_TRAILING = re.compile(r"(?:[']s)?[.,;:!?'-]*$")


@dataclass(frozen=True, slots=True)
class ListingFacts:
    """Public facts about the target job. Never evidence of the candidate's skills."""

    company: str
    title: str
    text: str
    technologies: tuple[str, ...] = ()

    @property
    def all_text(self) -> str:
        return f"{self.company}\n{self.title}\n{self.text}"


@dataclass(frozen=True, slots=True)
class Claim:
    text: str
    kind: str  # number | date | technology | name | link

    def as_dict(self) -> dict[str, str]:
        return {"claim": self.text, "kind": self.kind}


@dataclass(frozen=True, slots=True)
class ClaimsResult:
    unsupported: tuple[Claim, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return not self.unsupported

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "unsupported": [c.as_dict() for c in self.unsupported]}


# ---- vocabularies --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def lexicon() -> tuple[tuple[str, bool], ...]:
    """(term, exact_case) pairs from tech_lexicon.txt."""
    terms = []
    for line in LEXICON_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        exact = line.startswith("!")
        terms.append((line.removeprefix("!"), exact))
    return tuple(terms)


def _tech_pattern(extra: list[str]) -> re.Pattern[str]:
    terms = {term: exact for term, exact in lexicon()}
    for name in extra:
        name = name.strip()
        if len(name) > 1 and name not in terms:  # one-letter extras are too ambiguous
            terms[name] = False
    alternatives = [
        re.escape(t) if exact else f"(?i:{re.escape(t)})"
        for t, exact in sorted(terms.items(), key=lambda kv: len(kv[0]), reverse=True)
    ]
    return re.compile(r"(?<![\w.+#/-])(?:" + "|".join(alternatives) + r")(?![\w+#])")


def _numbers(text: str) -> set[str]:
    found = {_norm_number(m.group()) for m in _NUMBER.finditer(text)}
    found |= {NUMBER_WORDS[m.group().lower()] for m in _NUMBER_WORD.finditer(text)}
    return found


def _norm_number(raw: str) -> str:
    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return raw
    return format(value.normalize(), "f")


def _contains_word(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    return (
        re.search(r"(?<![\w])" + re.escape(needle) + r"(?![\w])", haystack, re.IGNORECASE)
        is not None
    )


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


# ---- the check -----------------------------------------------------------------------------


def check_claims(draft: str, profile: ProfileFacts, listing: ListingFacts) -> ClaimsResult:
    draft = draft.translate(_QUOTES)
    unsupported: list[Claim] = []

    def flag(text: str, kind: str) -> None:
        claim = Claim(text.strip(), kind)
        if claim not in unsupported:
            unsupported.append(claim)

    listing_text = listing.all_text
    profile_numbers = _numbers(profile.text)
    if profile.graduation_year:
        profile_numbers.add(str(profile.graduation_year))
    listing_numbers = _numbers(listing_text)
    listing_techs = {canonical_tech(t) for t in listing.technologies}
    tech_re = _tech_pattern([*profile.skills, *listing.technologies])
    profile_acronyms = _acronyms(profile.text)
    them = r"\b(?:[Yy]ou|[Yy]our|[Yy]ours)\b"
    if listing.company:
        them += r"|(?<!\w)" + re.escape(listing.company) + r"(?!\w)"
    owner_re = re.compile(f"(?P<me>{_FIRST_PERSON.pattern})|(?P<them>{them})")

    # Links and email addresses first, so their digits and dots are not read as numbers.
    for pattern in (_URL, _EMAIL):
        for m in list(pattern.finditer(draft)):
            link = m.group().rstrip(".,;:!?)").rstrip("/")
            bare = re.sub(r"^https?://(www\.)?|^www\.", "", link)
            known = any(bare in u for u in profile.urls) or _contains_word(
                profile.text + "\n" + listing_text, bare
            )
            if not known:
                flag(link, "link")
            draft = _blank(draft, m.start(), m.end())

    for sentence in _SENTENCE.split(draft):
        about_me = _FIRST_PERSON.search(sentence) is not None

        def theirs(pos: int, *, about: str = sentence, first_person: bool = about_me) -> bool:
            """May a listing fact at `pos` be used? Only when it is said about the
            company: the nearest pronoun before it is "you/your" or the company's
            name, or the sentence has no first person at all."""
            owner = _owner_before(about, pos, owner_re)
            return owner == "them" or (owner is None and not first_person)

        for m in list(_MONTH_YEAR.finditer(sentence)):
            year, month = int(m.group(2)), MONTHS[m.group(1).lower()]
            in_listing = theirs(m.start()) and _contains_word(listing_text, m.group())
            if (year, month) not in profile.months and not in_listing:
                flag(m.group(), "date")
            sentence = _blank(sentence, m.start(), m.end())

        for m in list(tech_re.finditer(sentence)):
            tech = canonical_tech(m.group())
            mine = tech_matches(tech, profile.skills) or _contains_word(profile.text, m.group())
            listed = tech in listing_techs or _contains_word(listing_text, m.group())
            if not (mine or (listed and theirs(m.start()))):
                flag(m.group(), "technology")
            sentence = _blank(sentence, m.start(), m.end())

        for m in _CAPITALISED_RUN.finditer(sentence):
            words = m.group().split()
            at_start = not sentence[: m.start()].strip(" \t\"'(-*•")
            missing = []
            for i, word in enumerate(words):
                word = _TRAILING.sub("", word)
                if not word or word.lower() in COMMON_CAPITALISED:
                    continue
                acronym = len(word) > 1 and word.isupper()
                if i == 0 and at_start and not acronym:
                    continue  # cannot tell "At" or "Building" from "Google" without a dictionary
                if acronym and word in profile_acronyms:
                    continue  # "CSE" for "Computer Science and Engineering"
                forms = [word, word[:-1]] if word.endswith("s") and len(word) > 2 else [word]
                if not any(
                    _contains_word(profile.text, f) or _contains_word(listing_text, f)
                    for f in forms
                ):
                    missing.append(word)
            if missing:
                flag(m.group().rstrip(".,;:!?"), "name")

        found = [*_NUMBER.finditer(sentence), *_NUMBER_WORD.finditer(sentence)]
        for m in sorted(found, key=lambda m: m.start()):
            raw = m.group()
            value = NUMBER_WORDS.get(raw.lower()) or _norm_number(raw)
            if value in profile_numbers or (value in listing_numbers and theirs(m.start())):
                continue
            flag(raw, "number")

    return ClaimsResult(tuple(unsupported))


_CONNECTORS = frozenset({"and", "of", "&", "for", "the", "in"})


def _acronyms(text: str) -> set[str]:
    """Initials of every run of capitalised words, connectors skipped:
    "Computer Science and Engineering" gives CS, CSE, SE, ..."""
    found: set[str] = set()
    run: list[str] = []
    for word in [*re.findall(r"[\w&]+", text), ""]:
        if word[:1].isupper():
            run.append(word[0])
            continue
        if word.lower() in _CONNECTORS and run:
            continue
        for i in range(len(run)):
            for j in range(i + 2, len(run) + 1):
                found.add("".join(run[i:j]))
        run = []
    return found


def _owner_before(sentence: str, pos: int, owner_re: re.Pattern[str]) -> str | None:
    """'me', 'them' or None: who the nearest pronoun before `pos` refers to."""
    last = None
    for m in owner_re.finditer(sentence, 0, pos):
        last = m
    if last is None:
        return None
    return "me" if last.lastgroup == "me" else "them"
