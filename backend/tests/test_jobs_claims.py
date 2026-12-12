"""The deterministic claims check: pure functions, a synthetic profile, no database."""

from datetime import date

import pytest

from app.db.models import CandidateProfile, ProfileEntry, ProfileSkill
from app.jobs.claims import ListingFacts, check_claims, lexicon
from app.jobs.profile import build_facts

PROFILE = CandidateProfile(
    full_name="Asha Rao",
    headline="Backend engineer: Python, FastAPI",
    summary="Built Ledgerly, a budgeting API covered by 210 tests.",
    graduation_year=2025,
    degree="B.Tech",
    degree_field="Computer Science and Engineering",
)
ENTRIES = [
    ProfileEntry(
        kind="experience",
        title="Software Engineer Intern",
        organization="Northwind Labs",
        start_date=date(2024, 6, 1),
        end_date=date(2024, 8, 1),
        description="Cut report latency by 40% with PostgreSQL indexes.",
        technologies=["Python", "PostgreSQL"],
    ),
    ProfileEntry(kind="link", title="GitHub", url="https://github.com/asha-rao"),
]
SKILLS = [ProfileSkill(name=n) for n in ("Python", "FastAPI", "PostgreSQL", "Docker", "Go")]
FACTS = build_facts(PROFILE, ENTRIES, SKILLS)
LISTING = ListingFacts(
    company="Zentro",
    title="Backend Engineer",
    text="Zentro moves 2 million payments a day on Kafka and Rust. Founded in 2019.",
    technologies=("Kafka", "Rust", "Python"),
)


def unsupported(draft: str, listing: ListingFacts = LISTING) -> list[tuple[str, str]]:
    return [(c.text, c.kind) for c in check_claims(draft, FACTS, listing).unsupported]


def test_a_draft_built_from_profile_facts_passes() -> None:
    draft = (
        "Subject: Backend Engineer at Zentro\n\n"
        "Hi team,\n\n"
        "I'm a 2025 B.Tech CSE graduate. At Northwind Labs (June 2024 to August 2024) "
        "I cut report latency by 40% with PostgreSQL indexes, and I built Ledgerly, "
        "a FastAPI service with 210 tests. Your 2 million payments a day on Kafka "
        "is the scale I want to learn from. Code: https://github.com/asha-rao\n\n"
        "Thanks,\nAsha Rao"
    )
    assert unsupported(draft) == []


@pytest.mark.parametrize(
    ("draft", "claim"),
    [
        ("I spent 3 years at Northwind Labs.", ("3", "number")),
        ("I have three years of experience.", ("three", "number")),
        ("I cut latency by 45%.", ("45", "number")),
        ("I joined Northwind Labs in March 2023.", ("March 2023", "date")),
        ("I worked at Contoso Systems.", ("Contoso Systems", "name")),
        ("I deployed it on Kubernetes.", ("Kubernetes", "technology")),
        ("Portfolio: https://asha.dev/work", ("https://asha.dev/work", "link")),
        ("Reach me at asha@example.com.", ("asha@example.com", "link")),
    ],
)
def test_invented_facts_are_caught(draft: str, claim: tuple[str, str]) -> None:
    assert claim in unsupported(draft)


def test_a_listing_technology_is_the_company_s_not_mine() -> None:
    # Said about the company: allowed. Claimed as my skill: rejected.
    assert unsupported("Your Kafka pipelines caught my eye.") == []
    assert unsupported("Zentro runs on Kafka, which interests me.") == []
    assert ("Kafka", "technology") in unsupported("I have used Kafka in production.")
    assert ("Rust", "technology") in unsupported("I write Rust, like your team.")


def test_listing_numbers_only_count_when_said_about_the_company() -> None:
    assert unsupported("You were founded in 2019.") == []
    assert ("2019", "number") in unsupported("I started coding in 2019.")


def test_numbers_are_compared_by_value() -> None:
    assert unsupported("I built a service with 210.0 tests.") == []
    assert unsupported("I wrote 210 tests.") == []


def test_acronyms_of_profile_phrases_pass() -> None:
    assert unsupported("I studied CSE.") == []
    assert ("ECE", "name") in unsupported("I studied ECE.")


def test_ambiguous_words_are_only_technologies_when_capitalised() -> None:
    # "go" and "rust" are words too; only the capitalised form is a claim.
    assert unsupported("I am eager to go further and let nothing rust.") == []
    assert unsupported("I write Go.") == []  # Go is a profile skill


def test_curly_quotes_and_sentence_starts_do_not_trip_the_check() -> None:
    curly = "I\N{RIGHT SINGLE QUOTATION MARK}m keen. Building reliable APIs is what I enjoy."
    assert unsupported(curly) == []


def test_result_serialises_for_storage() -> None:
    result = check_claims("I used Kubernetes.", FACTS, LISTING)
    assert result.as_dict() == {
        "passed": False,
        "unsupported": [{"claim": "Kubernetes", "kind": "technology"}],
    }


def test_stored_experience_durations_are_facts() -> None:
    profile = CandidateProfile(full_name="Asha Rao", years_experience=3.5)
    skills = [ProfileSkill(name="Python", years=2.5), ProfileSkill(name="Go")]
    facts = build_facts(profile, [], skills)
    assert "3.5 years" in facts.prompt and "Python (2.5 years)" in facts.prompt
    draft = "I have 3.5 years of experience, 2.5 of them in Python."
    assert check_claims(draft, facts, LISTING).unsupported == ()


def test_lexicon_loads_and_marks_ambiguous_words() -> None:
    terms = dict(lexicon())
    assert terms["PostgreSQL"] is False and terms["Go"] is True and terms["Express"] is True
