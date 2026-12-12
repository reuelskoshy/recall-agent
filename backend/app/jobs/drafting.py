"""Drafting: an outreach email or application answers for one shortlisted job.

Order of operations, so that nothing forbidden ever reaches the model:
1. Gates, in code, before any LLM call: the job must exist, be open and be
   eligible or flagged; an outreach email needs the company's contact policy
   to be "allowed" (a job with no known company is refused: fail closed). The
   database trigger from migration 0009 enforces the same policy again.
2. Resume choice: deterministic, with the reason stored on the draft.
3. Generate, then check: word limit, the company is named, and the claims
   check (claims.py). A failed draft is regenerated with the problems as
   feedback, up to JOBS_DRAFT_MAX_ATTEMPTS calls in total.
4. Only a draft that passes is stored, as needs_review. Nothing is ever sent:
   there is no sending code anywhere in Recall (Hard Rule 1).

Logs carry job ids and counts only, never draft text or profile facts.
"""

import asyncio
import json
import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.db.models import DRAFT_KINDS, Draft, Job, JobAnalysis, ResumeVariant
from app.jobs.claims import Claim, ClaimsResult, ListingFacts, check_claims
from app.jobs.profile import ProfileFacts, load_facts
from app.jobs.schemas import ExtractedJob
from app.llm.base import ChatMessage, LLMError, LLMProvider, TextDelta

logger = logging.getLogger(__name__)

DRAFTABLE_VERDICTS = ("eligible", "flagged")
MAX_ANSWER_WORDS = 150
MAX_LISTING_CHARS = 6_000
DEFAULT_QUESTIONS = (
    "Why do you want to work at {company}?",
    "Why are you a good fit for this role?",
)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

SYSTEM_PROMPT = """You write job application drafts for one candidate. The candidate
reviews and edits every draft and sends it themselves.

Strict rules:
- About the candidate, use ONLY the CANDIDATE FACTS. Never invent or round an
  employer, number, date, title, result or skill. If a fact is not there, leave
  it out.
- Never say the candidate knows a technology unless CANDIDATE FACTS list it,
  even if the listing asks for it.
- About the company, use only the LISTING, and mention exactly one specific
  detail from it (a product, team, problem or technology it names), not
  generic praise.
- Plain and specific. No flattery, no buzzwords, no placeholders like [Name],
  no links unless they are in CANDIDATE FACTS.
"""

OUTREACH_TASK = """Write a short email to the hiring team about the role. The body
must be under {max_words} words and end with the candidate's name. Return ONLY
this JSON object, no other text:
{{"subject": "...", "body": "..."}}"""

ANSWERS_TASK = """Answer each application question in the first person, under
{max_words} words per answer. Return ONLY this JSON object, no other text:
{{"answers": [{{"question": "...", "answer": "..."}}]}}"""


class DraftRefused(Exception):
    """The draft is not allowed (policy, verdict, missing data). Safe to show."""


@dataclass(frozen=True, slots=True)
class ResumeChoice:
    variant_id: uuid.UUID | None
    reason: str


@dataclass(slots=True)
class DraftOutcome:
    job_id: int
    kind: str
    resume: ResumeChoice
    draft_id: uuid.UUID | None = None
    attempts: int = 0
    claims: ClaimsResult | None = None
    problems: list[str] = field(default_factory=list)
    """Why the last attempt failed (empty on success). May quote the draft:
    show it to the candidate, never log it."""

    @property
    def ok(self) -> bool:
        return self.draft_id is not None


# ---- gates and choices (pure) --------------------------------------------------------------


def outreach_allowed(contact_policy: str | None) -> bool:
    """Only an explicit "allowed" permits outreach; unknown means no."""
    return contact_policy == "allowed"


def choose_resume(variants: Sequence[ResumeVariant], role_family: str) -> ResumeChoice:
    """Same role family first, then the default, then the only one there is."""
    if not variants:
        return ResumeChoice(None, "No resume variants are stored yet; upload one to attach it.")
    for v in variants:
        if v.target_role_family == role_family:
            return ResumeChoice(v.id, f'"{v.name}" targets {role_family} roles, like this one.')
    default = next((v for v in variants if v.is_default), None)
    if default is not None:
        return ResumeChoice(
            default.id, f'"{default.name}" is your default; no variant targets {role_family} roles.'
        )
    first = sorted(variants, key=lambda v: v.name)[0]
    return ResumeChoice(
        first.id,
        f'"{first.name}" was picked by name: no variant targets {role_family} roles '
        "and none is marked default.",
    )


def word_count(text: str) -> int:
    return len(text.split())


# ---- prompt and parsing --------------------------------------------------------------------


def build_messages(
    kind: str,
    facts: ProfileFacts,
    listing: ListingFacts,
    questions: Sequence[str],
    max_words: int,
    feedback: Sequence[str] = (),
) -> list[ChatMessage]:
    text = listing.text
    if len(text) > MAX_LISTING_CHARS:
        text = text[:MAX_LISTING_CHARS] + "\n[...]"
    if kind == "outreach_email":
        task = OUTREACH_TASK.format(max_words=max_words)
    else:
        task = ANSWERS_TASK.format(max_words=MAX_ANSWER_WORDS)
    parts = [
        f"CANDIDATE FACTS:\n{facts.prompt}",
        f"LISTING:\nCompany: {listing.company}\nTitle: {listing.title}\n{text}",
    ]
    if kind == "application_answers":
        parts.append("QUESTIONS:\n" + "\n".join(f"- {q}" for q in questions))
    if feedback:
        parts.append(
            "Your previous draft was rejected for these reasons. Write a new one that "
            "fixes all of them, using only the facts above:\n"
            + "\n".join(f"- {f}" for f in feedback)
        )
    return [
        ChatMessage(role="system", content=f"{SYSTEM_PROMPT}\n{task}"),
        ChatMessage(role="user", content="\n\n".join(parts)),
    ]


def _question_key(question: str) -> str:
    return " ".join(question.casefold().split())


def _json_object(reply: str) -> dict[str, Any] | None:
    cleaned = _FENCE.sub("", reply.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


@dataclass(frozen=True, slots=True)
class Parsed:
    stored: str
    """What is saved as the draft body."""
    checked: str
    """What the claims check reads (the candidate's words, not the questions)."""
    problems: tuple[str, ...]


def parse_draft(
    kind: str, reply: str, questions: Sequence[str], company: str, max_words: int
) -> Parsed:
    payload = _json_object(reply)
    if kind == "outreach_email":
        if payload is None:
            return Parsed("", "", ("The reply was not the JSON object asked for.",))
        subject = str(payload.get("subject") or "").strip()
        body = str(payload.get("body") or "").strip()
        problems = []
        if not body:
            problems.append("The email body was empty.")
        if (n := word_count(body)) >= max_words:
            problems.append(f"The body has {n} words; it must be under {max_words}.")
        if company and company.casefold() not in f"{subject}\n{body}".casefold():
            problems.append(f"The email never names the company, {company}.")
        return Parsed(f"Subject: {subject}\n\n{body}", f"{subject}\n{body}", tuple(problems))

    raw = payload.get("answers") if payload is not None else None
    if not isinstance(raw, list):
        return Parsed("", "", ("The reply was not the JSON object asked for.",))
    problems = []
    asked = {_question_key(q): q for q in questions}
    by_question: dict[str, str] = {}
    for n, item in enumerate(raw, start=1):
        item = item if isinstance(item, dict) else {}
        question = str(item.get("question") or "").strip()
        if not question:
            problems.append(f"Answer {n} does not say which question it answers.")
        elif (key := _question_key(question)) not in asked:
            problems.append(f'Answer {n} is for "{question}", which was not asked.')
        else:
            by_question[asked[key]] = str(item.get("answer") or "").strip()
    answers = [by_question.get(q, "") for q in questions]
    for q, a in zip(questions, answers, strict=True):
        if not a:
            problems.append(f'No answer was given to "{q}".')
        elif (n := word_count(a)) >= MAX_ANSWER_WORDS:
            problems.append(f'The answer to "{q}" has {n} words; keep it under {MAX_ANSWER_WORDS}.')
    pairs = list(zip(questions, answers, strict=True))
    stored = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in pairs)
    return Parsed(stored, "\n".join(a for _, a in pairs), tuple(problems))


def feedback_for(problems: Sequence[str], unsupported: Sequence[Claim]) -> list[str]:
    lines = list(problems)
    for c in unsupported:
        lines.append(
            f'"{c.text}" ({c.kind}) is not in the candidate facts. Remove it, or use only '
            "what the facts say. A technology the listing names may be mentioned only as the "
            "company's, never as the candidate's."
        )
    return lines


async def _complete(llm: LLMProvider, messages: list[ChatMessage], timeout_s: float) -> str:
    async with asyncio.timeout(timeout_s):
        parts = [e.text async for e in llm.stream_chat(messages) if isinstance(e, TextDelta)]
    return "".join(parts)


# ---- orchestration -------------------------------------------------------------------------


async def _load_job(session: AsyncSession, job_id: int) -> tuple[Job, ExtractedJob]:
    job = await session.get(Job, job_id, options=[selectinload(Job.company)])
    if job is None:
        raise DraftRefused(f"Job {job_id} does not exist.")
    if job.closed_at is not None:
        raise DraftRefused(f"Job {job_id} is closed.")
    analysis = await session.scalar(
        select(JobAnalysis).where(
            JobAnalysis.job_id == job.id, JobAnalysis.content_hash == job.content_hash
        )
    )
    verdict = analysis.verdict if analysis is not None else None
    if analysis is None or verdict not in DRAFTABLE_VERDICTS:
        raise DraftRefused(
            f"Job {job_id} is not shortlisted (verdict: {verdict or 'not analysed'}); "
            "only eligible or flagged jobs are drafted."
        )
    try:
        extracted = ExtractedJob.model_validate(analysis.extraction or {})
    except ValueError:
        extracted = ExtractedJob()
    return job, extracted


async def draft_for_job(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    llm: LLMProvider,
    job_id: int,
    kind: str,
    questions: Sequence[str] | None = None,
) -> DraftOutcome:
    """Draft for one job. Raises DraftRefused when a gate says no (before any LLM
    call). Otherwise returns an outcome: a stored draft, or why every attempt failed."""
    if kind not in DRAFT_KINDS:
        raise ValueError(f"unknown draft kind: {kind}")
    async with session_factory() as session:
        job, extracted = await _load_job(session, job_id)
        policy = job.company.contact_policy if job.company is not None else None
        if kind == "outreach_email" and not outreach_allowed(policy):
            raise DraftRefused(
                f"Outreach is not allowed for job {job_id}: the company's contact policy is "
                f"{policy or 'unknown (no company on record)'}. Draft application answers instead."
            )
        facts = await load_facts(session)
        if facts is None:
            raise DraftRefused("There is no candidate profile to draft from.")
        variants = list((await session.scalars(select(ResumeVariant))).all())
        company = job.company.name if job.company is not None else job.company_name
        listing = ListingFacts(
            company=company,
            title=job.title,
            text=job.raw_text,
            technologies=tuple(extracted.technologies),
        )

    resume = choose_resume(variants, extracted.role_family)
    asked = [q.strip() for q in (questions or ()) if q.strip()]
    if kind == "application_answers" and not asked:
        asked = [q.format(company=company or "the company") for q in DEFAULT_QUESTIONS]
    outcome = DraftOutcome(job_id=job_id, kind=kind, resume=resume)
    feedback: list[str] = []

    for attempt in range(1, settings.jobs_draft_max_attempts + 1):
        outcome.attempts = attempt
        messages = build_messages(
            kind, facts, listing, asked, settings.jobs_draft_max_words, feedback
        )
        try:
            reply = await _complete(llm, messages, settings.jobs_draft_timeout_s)
        except (LLMError, TimeoutError) as exc:
            outcome.problems = [f"The model call failed ({type(exc).__name__})."]
            outcome.claims = None
            continue
        parsed = parse_draft(kind, reply, asked, company, settings.jobs_draft_max_words)
        claims = check_claims(parsed.checked, facts, listing) if parsed.checked else None
        outcome.claims = claims
        outcome.problems = list(parsed.problems)
        if parsed.problems or claims is None or not claims.passed:
            feedback = feedback_for(parsed.problems, claims.unsupported if claims else ())
            continue

        async with session_factory() as session:
            draft = Draft(
                job_id=job_id,
                kind=kind,
                resume_variant_id=resume.variant_id,
                resume_reason=resume.reason,
                body=parsed.stored,
                status="needs_review",
                claims_check=claims.as_dict(),
                attempts=attempt,
            )
            session.add(draft)
            await session.commit()
            outcome.draft_id = draft.id
        logger.info("Drafted %s for job %s in %d attempt(s)", kind, job_id, attempt)
        return outcome

    logger.warning(
        "No %s stored for job %s: %d attempt(s) failed the checks", kind, job_id, outcome.attempts
    )
    return outcome
