from src.parser import load_functions, load_tests
from llm_sdk import Small_LLM_Model
from typing import Any, Callable
from src.call_intro import call_intro
import argparse
import json
import re
import time

NEG_INF = float('-inf')


def save_json_file(path: str, data: Any) -> None:
    """save the json output into the specified directory"""
    try:
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(
            "\n\033[94m[OK] Results written to "
            "data/output/function_calls.json\033[0m"
        )
    except PermissionError:
        exit("You dont have permissions to create a directory in this place")


def get_vocab(model: Small_LLM_Model) -> dict[int, str]:
    """Load the model vocabulary and return a token-id-to-string mapping."""
    path = model.get_path_to_vocab_file()
    with open(path, "r") as f:
        raw: dict = json.load(f)

    result: dict[int, str] = {}
    for k, v in raw.items():
        if isinstance(v, int):
            """ {"token_string": 42} format """
            result[v] = k
        else:
            """ {"42": "tokenstring"} format"""
            result[int(k)] = str(v)
    return result


def clean_token(token: str) -> str:
    """Replace BPE special characters with their readable chars equivalents."""
    return token.replace("Ġ", " ").replace("Ċ", "\n")


def func_name_validator(
    valid_names: list[str],
) -> tuple[Callable[[str], bool], Callable[[str], bool]]:
    """Build prefix and completion validators for function name generation."""

    def is_valid_prefix(partial: str) -> bool:
        """Return True if any value in valid_names starts with partial."""
        return any(name.startswith(partial) for name in valid_names)

    def is_complete(partial: str) -> bool:
        """Return True if partial exactly matches a value in valid_names."""
        return partial in valid_names

    return is_valid_prefix, is_complete


def pick_function_name(
    model: Small_LLM_Model,
    vocab: dict[int, str],
    prompt: str,
    funcs: Any
) -> str:
    """Use the LLM with constrained decoding
    to select the best function name."""
    func_names = [f.name for f in funcs]
    func_descriptions = "\n".join(
        f"- {f.name}({', '.join(f.parameters.keys())}): {f.description}"
        for f in funcs
    )
    llm_prompt = (
        f"Match the user request to the correct function name.\n"
        f"Example: 'Multiply 3 by 4' → fn_multiply_numbers\n"
        f"Available functions:\n{func_descriptions}\n"
        f"User request: {json.dumps(prompt)}\n"
        f"Function name: "
    )

    input_ids = model.encode(llm_prompt)[0]
    is_valid_prefix, is_complete = func_name_validator(func_names)
    result = constrained_generate(
        model,
        vocab,
        input_ids,
        is_valid_prefix,
        is_complete,
        max_tokens=30
    )

    return result.strip()


def params_numbers_validator(
) -> tuple[Callable[[str], bool], Callable[[str], bool]]:
    """Build validators that accept only valid numeric literals."""
    allowed_nums = "^[-0-9e.]+$"

    PARTIAL = re.compile(allowed_nums)
    FULL = re.compile(r'^-?\d+(\.\d+)?$')

    def is_valid_prefix(partial: str) -> bool:
        """Return True if partial contains only
        characters allowed in the regex pattern"""
        return bool(PARTIAL.match(partial)) if partial else True

    def is_complete(partial: str) -> bool:
        """Return True if partial is a complete numeric
        literal followed by trailing whitespace."""
        stripped = partial.rstrip()
        return bool(FULL.match(stripped)) and stripped != partial

    return is_valid_prefix, is_complete


def params_string_validator(
) -> tuple[Callable[[str], bool], Callable[[str], bool]]:
    """Build validators that accept only valid quoted string literals."""

    def is_valid_prefix(partial: str) -> bool:
        """Return True if partial can represent
        the start of a quoted string literal."""
        s = partial.lstrip()
        if not s:
            return True
        return s.startswith('"') and "\n" not in s

    def is_complete(partial: str) -> bool:
        """Return True if partial is a complete
        non-empty quoted string literal."""
        s = partial.lstrip()
        if not (len(s) >= 3 and s.startswith('"') and s.endswith('"')):
            return False
        content = s[1:-1]
        return bool(content.strip())

    return is_valid_prefix, is_complete


def params_regex_validator(
) -> tuple[Callable[[str], bool], Callable[[str], bool]]:
    """Build validators for regex parameter strings."""
    def is_valid_prefix(partial: str) -> bool:
        """Return True if partial can represent
        the start of a quoted regular expression literal."""
        s = partial.lstrip()
        if not s:
            return True
        if not s.startswith('"') or "\n" in s:
            return False
        content = s[1:]
        if content.startswith(".*"):
            return False
        return True

    def is_complete(partial: str) -> bool:
        """Return True if partial is a complete
        non empty quoted regular expression literal."""
        s = partial.lstrip()
        if not (len(s) >= 3 and s.startswith('"') and s.endswith('"')):
            return False
        return bool(s[1:-1].strip())

    return is_valid_prefix, is_complete


def params_boolean_validator(
) -> tuple[Callable[[str], bool], Callable[[str], bool]]:
    """Build validators that accept only true or false literals."""
    allowed = ("true", "false")

    def is_valid_prefix(partial: str) -> bool:
        """Return True if partial can be the start of a boolean literal."""
        s = partial.lstrip()
        return any(a.startswith(s) for a in allowed) if s else True

    def is_complete(partial: str) -> bool:
        """Return True if partial is exactly 'true' or 'false'."""
        return partial.lstrip() in allowed

    return is_valid_prefix, is_complete


def extract_param(
    model: Small_LLM_Model,
    vocab: dict[int, str],
    prompt: str,
    func: Any,
    param_name: str,
    param_type: str,
    already_done: dict[str, Any]
) -> Any:
    """Extract a single parameter value from the prompt using the LLM."""

    if param_name == "regex":
        show_already_done = {k: v for k, v in already_done.items()}
        regex_mechanics = (
            "Write the minimal regex that matches ONLY"
            " what needs to be replaced. "
            "Do NOT use .*\n"
        )
        max_tokens = 25
    else:
        show_already_done = {
            k: v
            for k, v in already_done.items()
            if isinstance(v, (int, float))
        }
        regex_mechanics = ""
        max_tokens = 25

    if param_type == "string" and param_name != "regex":
        extraction_hint = (
            "COPY THE EXACT VALUE FROM THE PROMPT "
            "WITHOUT ADDING EXTRAS AND DONT ANSWER ON THE QUESTIONS!!"
        )
    else:
        extraction_hint = ""

    original_prompt = prompt
    prompt = prompt.replace('"', "'")
    context = (
        f'User request: "{prompt}"\n'
        f'Function: {func.name} — {func.description}\n'
        + (
            f"Already extracted: {json.dumps(show_already_done)}\n"
            if show_already_done
            else ""
        )
        + regex_mechanics
        + extraction_hint
        + f'Value for "{param_name}" ({param_type}): '
    )

    input_ids: list[int] = model.encode(context)[0]

    if param_type in ("number", "integer"):
        is_valid_prefix, is_complete = params_numbers_validator()
        result = constrained_generate(
            model, vocab, input_ids,
            is_valid_prefix, is_complete,
            max_tokens=20
        )
        return int(result) if param_type == "integer" else float(result)

    if param_type == "boolean":
        is_valid_prefix, is_complete = params_boolean_validator()
        result = constrained_generate(
            model, vocab, input_ids,
            is_valid_prefix, is_complete,
            max_tokens=10
        )
        return result.strip() == "true"

    if param_name == "regex":
        is_valid_prefix, is_complete = params_regex_validator()
    else:
        is_valid_prefix, is_complete = params_string_validator()
    result = constrained_generate(
        model, vocab, input_ids,
        is_valid_prefix, is_complete,
        max_tokens=max_tokens,
        starting_token='"'
    )
    result = result.strip()
    if len(result) >= 2 and result.startswith('"') and result.endswith('"'):
        result = result[1:-1]

    def restore_quotes(s: str, original: str) -> str:
        """Restore double quoted substrings
        that were replaced with single quotes."""
        def replacer(m: re.Match[str]) -> str:
            """Replace a matched single-quoted substring with double quotes"""
            word = m.group(1)
            return f'"{word}"' if f'"{word}"' in original else m.group(0)
        return re.sub(r"'([^']+)'", replacer, s)
    result = restore_quotes(result, original_prompt)
    return result.strip()


def process_prompt(
    model: Small_LLM_Model,
    vocab: dict[int, str],
    prompt: str,
    funcs: list[Any]
) -> dict[str, Any] | Any:
    """Translate a single natural language prompt into a function call dict."""
    func_name = pick_function_name(model, vocab, prompt, funcs)
    func = next((f for f in funcs if f.name == func_name), None)

    if func is None:
        print(f"[warn] model chose unknown function '{func_name}'")
        return {"prompt": prompt, "name": func_name, "parameters": {}}

    parameters: Any = {}
    for param_name, param_info in func.parameters.items():
        param_type = param_info.type
        value = extract_param(
            model, vocab, prompt, func,
            param_name, param_type, parameters,
        )
        parameters[param_name] = value
    print("parameters:", parameters)
    return {"prompt": prompt, "name": func_name, "parameters": parameters}


def constrained_generate(
    model: Small_LLM_Model,
    vocab: dict[int, str],
    input_ids: list[int],
    is_valid_prefix: Callable[[str], bool],
    is_complete: Callable[[str], bool],
    max_tokens: int = 60,
    starting_token: str = ""
) -> str:
    """Generate a token sequence constrained
    to valid prefixes of a target schema."""
    generated = starting_token
    current_ids = list(input_ids)

    if starting_token:
        start_ids = model.encode(starting_token)[0].tolist()
        current_ids = current_ids + start_ids

    for _ in range(max_tokens):
        logits = model.get_logits_from_input_ids(current_ids)
        masked = [NEG_INF] * len(logits)

        for token_id, score in enumerate(logits):
            if token_id not in vocab:
                continue
            next_item = generated + clean_token(vocab[token_id])
            if is_valid_prefix(next_item):
                masked[token_id] = score

        best_id = masked.index(max(masked))

        if masked[best_id] == NEG_INF:
            break

        generated += clean_token(vocab[best_id])
        current_ids.append(best_id)

        print("->", generated)

        if is_complete(generated):
            break

    s = generated.lstrip()
    if s.startswith('"') and not (s.endswith('"') and len(s) >= 3):
        generated = generated.rstrip() + '"'

    return generated


if __name__ == "__main__":
    try:
        start_total_time = time.time()

        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--functions_definition",
            default="data/input/functions_definition.json"
        )
        parser.add_argument(
            "--input",
            default="data/input/function_calling_tests.json"
        )
        parser.add_argument(
            "--output",
            default="data/output/function_calls.json"
        )
        args = parser.parse_args()

        llm_model = Small_LLM_Model()
        vocab = get_vocab(llm_model)

        funcs = load_functions(args.functions_definition).functions
        tests = load_tests(args.input).prompts

        call_intro()
        results: list[dict[str, Any]] = []
        total = len(tests)
        counter = 1
        for item in tests:
            prompt = item.prompt
            print(f"\033[92m[{counter}/{total}] Processing:\033[0m '{prompt}'")
            result = process_prompt(llm_model, vocab, prompt, funcs)
            results.append(result)
            counter += 1

        save_json_file(args.output, results)

        end_total_time = time.time()
        total_seconds = end_total_time - start_total_time

        print(
            f"\n\033[96m[TOTAL TIME] Completed all {total} prompts in "
            f"{total_seconds:.2f} seconds\033[0m"
        )
    except KeyboardInterrupt:
        exit("\nCall Me Maybe Interrupted!")
