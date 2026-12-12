"""Drafting: policy and verdict gates, resume choice, the check-and-regenerate loop."""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Sequence
from datetime import date
from typing import Any

import pytest
from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import (
    CandidateProfile,
    Draft,
    Job,
    JobAnalysis,
    ProfileEntry,
    ProfileSkill,
    ResumeVariant,
)
from app.db.session import SessionLocal
from app.jobs.dedup import RawListing, upsert_listing
from app.jobs.drafting import (
    DraftRefused,
    choose_resume,
    draft_for_job,
    outreach_allowed,
    parse_draft,
)
from app.llm.base import (
    ChatMessage,
    LLMError,
    LLMProvider,
    StreamEnd,
    StreamEvent,
    TextDelta,
    ToolSpec,
)
from tests.test_jobs_schema import make_company

LISTING_TEXT = "Zentro moves payments on Kafka. Python and PostgreSQL. Bengaluru."
GOOD_EMAIL = {
    "subject": "Backend Engineer at Zentro",
    "body": "Hi team, I built Ledgerly, a FastAPI service with 210 tests, and used "
    "PostgreSQL at Northwind Labs. Your Kafka payments work interests me. Thanks, Asha Rao",
}
INVENTED_EMAIL = {
    "subject": "Backend Engineer at Zentro",
    "body": "Hi team, I ran Kafka at Contoso for 4 years. Thanks, Asha Rao",
}


class ScriptedLLM(LLMProvider):
    """Returns the scripted replies in order: a dict (as JSON), text, an exception or "hang"."""

    name = "scripted"
    model = "scripted-model"

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.prompts: list[list[ChatMessage]] = []

    async def stream_chat(
        self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[StreamEvent]:
        self.prompts.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if reply == "hang":
            await asyncio.sleep(3600)
        yield TextDelta(reply if isinstance(reply, str) else json.dumps(reply))
        yield StreamEnd(finish_reason="stop")


def settings(**overrides: Any) -> Settings:
    return Settings(**{"jobs_enabled": True, "jobs_draft_timeout_s": 2, **overrides})


async def seed_profile() -> None:
    async with SessionLocal() as session:
        session.add(
            CandidateProfile(
                full_name="Asha Rao",
                summary="Built Ledgerly, a FastAPI budgeting API covered by 210 tests.",
                graduation_year=2025,
            )
        )
        session.add(
            ProfileEntry(
                kind="experience",
                title="Software Engineer Intern",
                organization="Northwind Labs",
                start_date=date(2024, 6, 1),
                description="Tuned PostgreSQL queries.",
                technologies=["Python", "PostgreSQL"],
            )
        )
        session.add_all(ProfileSkill(name=n) for n in ("Python", "FastAPI", "PostgreSQL"))
        await session.commit()


async def make_job(
    policy: str | None = "allowed", verdict: str | None = "eligible", closed: bool = False
) -> int:
    company_id = await make_company(policy, name="Zentro") if policy else None
    async with SessionLocal() as session:
        result = await upsert_listing(
            session,
            RawListing(
                source="greenhouse",
                external_id=uuid.uuid4().hex,
                title="Backend Engineer",
                url="https://boards.example.com/zentro/1",
                raw_text=LISTING_TEXT,
                company_name="Zentro",
                location_raw="Bengaluru",
            ),
            company_id,
        )
        job = await session.get(Job, result.job_id)
        assert job is not None
        if closed:
            job.closed_at = await session.scalar(select(func.now()))
        session.add(
            JobAnalysis(
                job_id=job.id,
                content_hash=job.content_hash,
                extraction={"role_family": "engineering", "technologies": ["Kafka", "Python"]},
                extractor_version="test",
                verdict=verdict,
            )
        )
        await session.commit()
        return job.id


async def drafts() -> list[Draft]:
    async with SessionLocal() as session:
        return list((await session.scalars(select(Draft))).all())


# ---- pure ----------------------------------------------------------------------------------


def test_only_an_explicit_allowed_policy_permits_outreach() -> None:
    assert outreach_allowed("allowed")
    for policy in ("do_not_contact", "application_form_only", None, "", "ALLOWED"):
        assert not outreach_allowed(policy)


def test_resume_choice_prefers_role_family_then_default() -> None:
    eng = ResumeVariant(id=uuid.uuid4(), name="Engineering CV", target_role_family="engineering")
    general = ResumeVariant(id=uuid.uuid4(), name="General CV", is_default=True)
    data = ResumeVariant(id=uuid.uuid4(), name="Data CV", target_role_family="operations")
    assert choose_resume([general, eng], "engineering").variant_id == eng.id
    picked = choose_resume([general, data], "engineering")
    assert picked.variant_id == general.id and "default" in picked.reason
    assert choose_resume([data], "engineering").variant_id == data.id
    none = choose_resume([], "engineering")
    assert none.variant_id is None and "No resume variants" in none.reason


def test_parse_checks_word_limit_and_company_name() -> None:
    long_body = " ".join(["word"] * 130) + " Zentro"
    parsed = parse_draft(
        "outreach_email", json.dumps({"subject": "Hi", "body": long_body}), [], "Zentro", 120
    )
    assert any("must be under 120" in p for p in parsed.problems)
    nameless = parse_draft(
        "outreach_email", '{"subject": "Hi", "body": "Hello"}', [], "Zentro", 120
    )
    assert any("never names the company" in p for p in nameless.problems)
    assert parse_draft("outreach_email", "Sure! Here you go.", [], "Zentro", 120).problems


def test_parse_answers_pairs_questions_with_answers() -> None:
    reply = '```json\n{"answers": [{"question": "Why us?", "answer": "Your Kafka work."}]}\n```'
    parsed = parse_draft("application_answers", reply, ["Why us?", "Why you?"], "Zentro", 120)
    assert parsed.stored.startswith("Q: Why us?\nA: Your Kafka work.")
    assert parsed.problems == ('No answer was given to "Why you?".',)
    assert "Why us?" not in parsed.checked  # questions are not the candidate's claims


def test_parse_answers_matches_by_question_not_position() -> None:
    reply = json.dumps(
        {
            "answers": [
                {"question": "why you?", "answer": "I built Ledgerly."},
                {"question": "Why us?", "answer": "Your Kafka work."},
            ]
        }
    )
    parsed = parse_draft("application_answers", reply, ["Why us?", "Why you?"], "Zentro", 120)
    assert parsed.problems == ()
    assert parsed.stored == "Q: Why us?\nA: Your Kafka work.\n\nQ: Why you?\nA: I built Ledgerly."


def test_parse_answers_rejects_answers_it_cannot_place() -> None:
    reply = json.dumps(
        {
            "answers": [
                {"answer": "Your Kafka work."},
                {"question": "What is your notice period?", "answer": "Two weeks."},
            ]
        }
    )
    parsed = parse_draft("application_answers", reply, ["Why us?", "Why you?"], "Zentro", 120)
    assert "Answer 1 does not say which question it answers." in parsed.problems
    assert 'Answer 2 is for "What is your notice period?", which was not asked.' in parsed.problems
    assert 'No answer was given to "Why us?".' in parsed.problems


# ---- the contact-policy gate (Hard Rule 4) -------------------------------------------------


@pytest.mark.parametrize("policy", ["do_not_contact", "application_form_only", None])
async def test_outreach_is_impossible_without_an_allowed_policy(
    db: None, policy: str | None
) -> None:
    await seed_profile()
    job_id = await make_job(policy=policy)
    llm = ScriptedLLM(GOOD_EMAIL)
    with pytest.raises(DraftRefused, match="Outreach is not allowed"):
        await draft_for_job(SessionLocal, settings(), llm, job_id, "outreach_email")
    assert llm.prompts == []  # refused before the model was ever called
    assert await drafts() == []


async def test_do_not_contact_still_gets_application_answers(db: None) -> None:
    await seed_profile()
    job_id = await make_job(policy="do_not_contact")
    reply = {
        "answers": [
            {"question": "Why do you want to work at Zentro?", "answer": "I built Ledgerly."},
            {"question": "Why are you a good fit for this role?", "answer": "I use FastAPI."},
        ]
    }
    outcome = await draft_for_job(
        SessionLocal, settings(), ScriptedLLM(reply), job_id, "application_answers"
    )
    assert outcome.ok
    [draft] = await drafts()
    assert (
        draft.kind == "application_answers" and "Why do you want to work at Zentro?" in draft.body
    )


# ---- other gates ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"verdict": "rejected"}, "not shortlisted"),
        ({"verdict": None}, "not shortlisted"),
        ({"closed": True}, "is closed"),
    ],
)
async def test_only_open_shortlisted_jobs_are_drafted(
    db: None, kwargs: dict[str, Any], message: str
) -> None:
    await seed_profile()
    job_id = await make_job(**kwargs)
    with pytest.raises(DraftRefused, match=message):
        await draft_for_job(SessionLocal, settings(), ScriptedLLM(), job_id, "outreach_email")


async def test_unknown_job_and_missing_profile_are_refused(db: None) -> None:
    with pytest.raises(DraftRefused, match="does not exist"):
        await draft_for_job(SessionLocal, settings(), ScriptedLLM(), 999_999, "outreach_email")
    job_id = await make_job()
    with pytest.raises(DraftRefused, match="no candidate profile"):
        await draft_for_job(SessionLocal, settings(), ScriptedLLM(), job_id, "outreach_email")


# ---- generate, check, regenerate -----------------------------------------------------------


async def test_a_clean_draft_is_stored_for_review(db: None) -> None:
    await seed_profile()
    job_id = await make_job()
    llm = ScriptedLLM(GOOD_EMAIL)
    outcome = await draft_for_job(SessionLocal, settings(), llm, job_id, "outreach_email")
    assert outcome.ok and outcome.attempts == 1
    [draft] = await drafts()
    assert draft.status == "needs_review" and draft.attempts == 1
    assert draft.claims_check == {"passed": True, "unsupported": []}
    assert draft.body.startswith("Subject: Backend Engineer at Zentro\n\n")
    assert "No resume variants" in draft.resume_reason
    # The prompt holds profile facts and the listing, and nothing else private.
    prompt = llm.prompts[0][1].content
    assert "Ledgerly" in prompt and LISTING_TEXT in prompt


async def test_a_fabricated_draft_is_regenerated_with_feedback(db: None) -> None:
    await seed_profile()
    job_id = await make_job()
    llm = ScriptedLLM(INVENTED_EMAIL, GOOD_EMAIL)
    outcome = await draft_for_job(SessionLocal, settings(), llm, job_id, "outreach_email")
    assert outcome.ok and outcome.attempts == 2
    feedback = llm.prompts[1][1].content
    assert '"Contoso"' in feedback and '"4"' in feedback and '"Kafka"' in feedback
    [draft] = await drafts()
    assert draft.attempts == 2 and "Contoso" not in draft.body


async def test_nothing_is_stored_when_every_attempt_fails(db: None) -> None:
    await seed_profile()
    job_id = await make_job()
    llm = ScriptedLLM(INVENTED_EMAIL, "not json", LLMError("down"))
    outcome = await draft_for_job(
        SessionLocal, settings(jobs_draft_max_attempts=3), llm, job_id, "outreach_email"
    )
    assert not outcome.ok and outcome.attempts == 3
    assert outcome.problems == ["The model call failed (LLMError)."]
    assert await drafts() == []


async def test_a_hanging_model_hits_the_deadline(db: None) -> None:
    await seed_profile()
    job_id = await make_job()
    llm = ScriptedLLM("hang", GOOD_EMAIL)
    outcome = await draft_for_job(
        SessionLocal, settings(jobs_draft_timeout_s=0.1), llm, job_id, "outreach_email"
    )
    assert outcome.ok and outcome.attempts == 2


async def test_logs_hold_no_draft_text_or_profile_facts(
    db: None, caplog: pytest.LogCaptureFixture
) -> None:
    await seed_profile()
    job_id = await make_job()
    caplog.set_level(logging.DEBUG, logger="app.jobs")
    await draft_for_job(
        SessionLocal, settings(), ScriptedLLM(INVENTED_EMAIL, GOOD_EMAIL), job_id, "outreach_email"
    )
    for secret in ("Ledgerly", "Asha", "Northwind", "Contoso", "Kafka"):
        assert secret not in caplog.text
