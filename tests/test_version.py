"""The package reports one version everywhere, and main is always newer than the release the example workflow pins."""

import re
from pathlib import Path

from packaging.version import Version

from llm_eval_kit import __version__

ROOT = Path(__file__).resolve().parent.parent


def _pinned_release() -> str:
    """The tag the example workflow pins the kit to, from its `# vX.Y.Z` comment."""
    text = (ROOT / "examples" / "github-workflow.yml").read_text(encoding="utf-8")
    tags = set(re.findall(r"uses: SushantTusharJoshi/llm-eval-kit@[0-9a-f]{40} # v(\S+)", text))
    assert len(tags) == 1, tags
    return tags.pop()


def test_pyproject_and_package_agree():
    # tomllib is Python 3.11+, and CI also runs 3.10
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.findall(r'(?m)^version = "([^"]+)"$', text) == [__version__]


def test_main_is_newer_than_the_pinned_release():
    """main carries the next version (a .dev version until it is released), so code past the newest release never
    reports that release's number. A PR that moves the example pin to a new release also moves main to the next
    .dev version. A release bump (for example 0.1.2.dev0 to 0.1.2) still passes, because the pin follows the tag."""
    assert Version(__version__) > Version(_pinned_release())
