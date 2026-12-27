import json
from pathlib import Path
from typing import Any, Dict, List
from pydantic import (
        BaseModel,
        ValidationError,
        field_validator,
        model_validator
)


ALLOWED_TYPES = {"string", "number", "boolean", "integer"}


class Param(BaseModel):
    """Represents a single function parameter with its type.
        Attributes:
        type: The parameter type, must be one of the ALLOWED_TYPES.
    """
    type: str

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        """Ensure the parameter type is among the allowed values."""
        if value not in ALLOWED_TYPES:
            raise ValueError("invalid type")
        return value


class ReturnType(BaseModel):
    """Represents the return type of a function."""
    type: str


class FunctionDef(BaseModel):
    """Represents a single callable function definition."""
    name: str
    description: str
    parameters: Dict[str, Param]
    returns: ReturnType

    @field_validator("name", "description")
    @classmethod
    def validate_text(cls, value: str) -> str:
        """Ensure name and description are non-empty strings."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be non empty string")
        return value.strip()

    @field_validator("parameters")
    @classmethod
    def validate_params(cls, value: Dict[str, Param]) -> Dict[str, Param]:
        """Ensure at least one parameter is defined."""
        if not value:
            raise ValueError("parameters required")
        return value


class FunctionsFile(BaseModel):
    """Represents the full functions definition input file."""
    functions: List[FunctionDef]

    @model_validator(mode="after")
    def unique_names(self) -> Any:
        """Ensure all function names are unique across the file."""
        names = [f.name for f in self.functions]
        if len(names) != len(set(names)):
            raise ValueError("duplicate names")
        return self


class PromptItem(BaseModel):
    """Represents a single natural language prompt entry."""
    prompt: str

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        """Ensure the prompt is a non-empty string."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("prompt must be non empty string")
        return value.strip()


class PromptFile(BaseModel):
    """Represents the full prompts input file."""
    prompts: List[PromptItem]


def format_validation_error(
        e: ValidationError,
        file_path: str,
        root_key: str
) -> Any:
    """Print a readable messages for each Pydantic validation error."""
    file_name = Path(file_path).name

    for err in e.errors():
        loc = err["loc"]
        msg = err["msg"]

        index = None
        field_parts = []

        for item in loc:
            if item == root_key:
                continue
            if isinstance(item, int):
                index = item + 1
            else:
                field_parts.append(str(item))

        field = ".".join(field_parts) if field_parts else "unknown"
        row = index if index is not None else "?"

        print(f"\033[91m{file_name}#{row}\033[0m ({field}) -> {msg}")


def load_functions(path: str) -> FunctionsFile:
    """Load and validate the function definitions JSON file."""
    try:
        with open(path, "r") as file:
            data = json.load(file)
    except FileNotFoundError:
        raise SystemExit(f"[error] Function definition file not found: {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(
            f"[error] Invalid JSON in functions definition file: {e}"
        )

    if not isinstance(data, list):
        raise ValueError("functions file must be list")

    try:
        return FunctionsFile(functions=data)
    except ValidationError as e:
        format_validation_error(e, path, "functions")
        raise SystemExit(1)


def load_tests(path: str) -> PromptFile:
    """Load and validate the prompts input JSON file."""
    try:
        with open(path, "r") as file:
            data = json.load(file)
    except FileNotFoundError:
        raise SystemExit(f"[error] Input prompts file not found: {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"[error] Invalid JSON in input prompts file: {e}")

    if not isinstance(data, list):
        raise ValueError("tests file must be list")

    try:
        return PromptFile(prompts=data)
    except ValidationError as e:
        format_validation_error(e, path, "prompts")
        raise SystemExit(1)
