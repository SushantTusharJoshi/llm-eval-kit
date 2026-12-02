"""Load eval suites from YAML or JSON files."""

import json
import re
from pathlib import Path

import yaml

from llm_eval_kit.config import ENV_VAR_NAME_PATTERN, EvalSuite


def _check_embedder_block(raw: dict) -> None:
    """Refuse a key pasted into the suite before pydantic, whose errors would echo the value."""
    block = raw.get("embedder")
    if not isinstance(block, dict):
        return
    if "api_key" in block:
        raise ValueError(
            "embedder: api_key is not allowed in a suite file; put the key in an environment variable "
            "and name that variable with api_key_env"
        )
    env = block.get("api_key_env")
    if env is not None and not (isinstance(env, str) and re.fullmatch(ENV_VAR_NAME_PATTERN, env)):
        raise ValueError(
            "embedder: api_key_env must be the name of an environment variable "
            "(letters, digits and underscores), not the key itself"
        )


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
    return EvalSuite(**raw)
