"""Load eval suites from YAML or JSON files."""

import json
import math
from pathlib import Path

import yaml

from llm_eval_kit.config import EMBEDDER_FIELDS, EvalSuite, api_key_env_problem, base_url_problem


def _check_embedder_block(raw: dict) -> None:
    """Validate the embedder block before pydantic, whose errors would echo a pasted key.

    Every message here is fixed text: no field name or value from the suite is repeated.
    """
    if "embedder" not in raw or raw["embedder"] is None:
        return
    block = raw["embedder"]
    if not isinstance(block, dict):
        raise ValueError("embedder must be a mapping")
    if "api_key" in block:
        raise ValueError(
            "embedder: api_key is not allowed in a suite file; put the key in an environment variable "
            "and name that variable with api_key_env"
        )
    unknown = [k for k in block if k not in EMBEDDER_FIELDS]
    if unknown:
        raise ValueError(
            f"embedder: {len(unknown)} unknown field(s); allowed fields are {', '.join(EMBEDDER_FIELDS)}"
        )
    if block.get("provider", "mock") not in ("mock", "openai"):
        raise ValueError("embedder: provider must be mock or openai")
    if "model" in block and block["model"] is not None and not isinstance(block["model"], str):
        raise ValueError("embedder: model must be a string")
    if "api_key_env" in block:
        problem = api_key_env_problem(block["api_key_env"])
        if problem:
            raise ValueError(problem)
    if block.get("base_url") is not None:
        problem = base_url_problem(block["base_url"])
        if problem:
            raise ValueError(problem)
    price = block.get("price_per_1k_tokens")
    if price is not None and not _is_price(price):
        raise ValueError("embedder: price_per_1k_tokens must be a number of USD, 0 or more")


def _is_price(value: object) -> bool:
    """A finite number 0 or more; a whole number too large for a float is refused, not a traceback."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _check_judge_block(raw: dict) -> None:
    """Check the judge base_url before pydantic, whose errors would echo the URL. Fixed text only."""
    block = raw.get("judge")
    if isinstance(block, dict) and block.get("base_url") is not None:
        problem = base_url_problem(block["base_url"], "judge")
        if problem:
            raise ValueError(problem)


def load_suite(path: str | Path) -> EvalSuite:
    """Load and validate an eval suite from a YAML or JSON file.

    Raises FileNotFoundError if the path doesn't exist.
    Raises ValueError for unsupported file extensions or malformed content.
    Raises pydantic.ValidationError for schema violations.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Suite file not found: {path}")

    suffix = path.suffix.lower()

    if suffix in (".yaml", ".yml"):
        with open(path) as f:
            raw = yaml.safe_load(f)
    elif suffix == ".json":
        with open(path) as f:
            raw = json.load(f)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Use .yaml, .yml, or .json")

    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping at top level, got {type(raw).__name__}")

    _check_embedder_block(raw)
    _check_judge_block(raw)
    return EvalSuite(**raw)
