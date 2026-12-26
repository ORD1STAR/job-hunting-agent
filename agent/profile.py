"""Profile builder: CV PDF -> text -> draft profile.json, which the user edits and approves.

The approved profile is the single source of truth for scoring and letters, so
`run` refuses to work from a draft.
"""

from pathlib import Path

from agent.llm import EXTRACTION_MODEL, LLM, Usage
from agent.prompts import load_prompt
from agent.schemas import Profile


class ProfileNotApproved(RuntimeError):
    pass


def extract_cv_text(pdf_path: str | Path) -> str:
    """Text of every page; pdfplumber first, PyMuPDF as a fallback."""
    try:
        import pdfplumber

        with pdfplumber.open(str(pdf_path)) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    except ImportError:
        import fitz

        with fitz.open(str(pdf_path)) as doc:
            text = "\n".join(page.get_text() for page in doc)
    if not text.strip():
        raise ValueError(f"no text found in {pdf_path} (scanned PDF? run OCR first)")
    return text


def build_profile(llm: LLM, cv_text: str) -> tuple[Profile, Usage]:
    prompt = load_prompt("profile_v1")
    result = llm.structured(
        model=EXTRACTION_MODEL, system=prompt.text, user=f"<cv>\n{cv_text}\n</cv>", schema=Profile
    )
    profile: Profile = result.parsed
    # a fresh extraction is always a draft, whatever the model returned
    return profile.model_copy(update={"approved": False}), result.usage


def save_profile(profile: Profile, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_profile(path: str | Path, require_approved: bool = True) -> Profile:
    profile = Profile.model_validate_json(Path(path).read_text(encoding="utf-8"))
    if require_approved and not profile.approved:
        raise ProfileNotApproved(
            f"{path} is a draft: review and edit it, then run `python -m agent profile approve`"
        )
    return profile


def approve_profile(path: str | Path) -> Profile:
    """Validate the (hand-edited) file and mark it approved."""
    profile = load_profile(path, require_approved=False).model_copy(update={"approved": True})
    save_profile(profile, path)
    return profile
