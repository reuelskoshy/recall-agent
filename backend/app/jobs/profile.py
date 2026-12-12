"""The candidate profile as facts: one text block for the drafting prompt, and
the same facts in the form the claims check compares against.

Both come from the same rows, so whatever the model was shown is exactly what
the check accepts. Nothing here is logged: this is private data.
"""

from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import CandidateProfile, ProfileEntry, ProfileSkill
from app.jobs.scoring import canonical_tech

_ENTRY_HEADINGS = {
    "education": "Education",
    "experience": "Experience",
    "project": "Projects",
    "achievement": "Achievements",
    "link": "Links",
}


@dataclass(frozen=True, slots=True)
class ProfileFacts:
    """Everything a draft may say about the candidate."""

    name: str
    prompt: str
    """The facts block shown to the model."""
    text: str
    """All profile text, for matching numbers, names and technologies."""
    skills: frozenset[str]
    """Canonical technology names (skills plus entry technologies)."""
    months: frozenset[tuple[int, int]]
    """(year, month) of every entry's start and end date."""
    urls: frozenset[str]
    graduation_year: int | None


def _month(d: date | None) -> str:
    return d.strftime("%B %Y") if d else ""


def _entry_line(e: ProfileEntry) -> str:
    head = e.title
    if e.organization:
        head += f", {e.organization}"
    if e.location:
        head += f" ({e.location})"
    if e.start_date or e.end_date:
        end = _month(e.end_date) if e.end_date else "present"
        head += f", {_month(e.start_date)} to {end}" if e.start_date else f", until {end}"
    parts = [f"- {head}"]
    if e.description:
        parts.append(f"  {e.description}")
    if e.technologies:
        parts.append(f"  Technologies: {', '.join(e.technologies)}")
    if e.url:
        parts.append(f"  Link: {e.url}")
    return "\n".join(parts)


def _skill_line(skill: ProfileSkill) -> str:
    return f"{skill.name} ({skill.years:g} years)" if skill.years else skill.name


def build_facts(
    profile: CandidateProfile, entries: list[ProfileEntry], skills: list[ProfileSkill]
) -> ProfileFacts:
    lines = [f"Name: {profile.full_name}"]
    if profile.headline:
        lines.append(f"Headline: {profile.headline}")
    if profile.summary:
        lines.append(f"Summary: {profile.summary}")
    if profile.degree or profile.degree_field:
        degree = " in ".join(x for x in (profile.degree, profile.degree_field) if x)
        lines.append(f"Degree: {degree}")
    if profile.graduation_year:
        lines.append(f"Graduation year: {profile.graduation_year}")
    if profile.years_experience:
        lines.append(f"Experience: {profile.years_experience:g} years")
    for kind, heading in _ENTRY_HEADINGS.items():
        rows = [e for e in entries if e.kind == kind]
        if rows:
            lines.append(f"\n{heading}:")
            lines.extend(_entry_line(e) for e in rows)
    if skills:
        lines.append(f"\nSkills: {', '.join(map(_skill_line, skills))}")
    prompt = "\n".join(lines)

    months = {
        (d.year, d.month) for e in entries for d in (e.start_date, e.end_date) if d is not None
    }
    techs = [s.name for s in skills] + [t for e in entries for t in e.technologies or ()]
    return ProfileFacts(
        name=profile.full_name,
        prompt=prompt,
        text=prompt,
        skills=frozenset(canonical_tech(t) for t in techs if t.strip()),
        months=frozenset(months),
        urls=frozenset(e.url.rstrip("/") for e in entries if e.url),
        graduation_year=profile.graduation_year,
    )


async def load_facts(session: AsyncSession) -> ProfileFacts | None:
    profile = await session.get(CandidateProfile, 1)
    if profile is None:
        return None
    entries = list(
        (
            await session.scalars(
                select(ProfileEntry).order_by(
                    ProfileEntry.kind, ProfileEntry.sort_order, ProfileEntry.start_date.desc()
                )
            )
        ).all()
    )
    skills = list((await session.scalars(select(ProfileSkill).order_by(ProfileSkill.name))).all())
    return build_facts(profile, entries, skills)
