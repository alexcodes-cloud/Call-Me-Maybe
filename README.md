*This project has been created as part of the 42 curriculum by `yel-azim`.*

# Call Me Maybe — Function Calling with Constrained LLM Decoding

## Description

**Call Me Maybe** is a function calling pipeline that translates natural language prompts into structured, machine executable JSON function calls using a small local LLM which is (Qwen/Qwen3-0.6B).

Instead of asking the model to generate a JSON (wrong 30% of the time), the system uses **constrained decoding** to guide token generation step-by-step, guaranteeing 100% valid JSON output every time.

Given a prompt like `"What is the sum of 2 and 3?"`, the output is:
```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

---

## Instructions

### Installation
```bash
make install
# or manually:
uv sync
```

### Running
```bash
# With default paths
make run

# With custom paths
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

### Linting
```bash
make lint         # flake8 + mypy
```

### Cleaning
```bash
make clean
```

---

## Algorithm Explanation

The pipeline processes each prompt in two phases: **function name selection**, then **parameter extraction**. Both use the same core engine: `constrained_generate`.

### Core Engine — `constrained_generate`

Every generation step works identically:
 
1. Feed the current `input_ids` to the model and get raw logits over the full vocabulary (151,936 tokens for Qwen3-0.6B).
2. For every token in the vocabulary, simulate appending it: `next_item = already_generated + clean_token(vocab[token_id])`.
3. Call `is_valid_prefix(next_item)` — if it returns `False`, mask that token to `-inf`.
4. Take the `argmax` of the surviving logits (greedy decoding).
5. Append the winning token and repeat.
6. Stop when `is_complete(already_generated)` returns `True` or `max_tokens` is reached.

This means the model never gets to emit a structurally wrong token, cause every step is valid by construction.

---

### Phase 1 — Function Selection
`pick_function_name` builds a prompt that lists all available functions with their signatures and descriptions, ending with `Value for "function_name": `. It then calls `constrained_generate` with a `func_name_validator`:

- **`is_valid_prefix(partial)`** — returns `True` if `partial` is a prefix of at least one known function name.
- **`is_complete(partial)`** — returns `True` if `partial` exactly matches a known function name.

The model is therefore forced to spell out a valid function name character by character. It cannot hallucinate an unknown name, any token that would diverge from all valid names is immediately masked out.

---

### Phase 2 — Parameter Extraction

For each parameter declared in the selected function, `extract_param` builds a fresh context string containing:
- The user's request (with `"` replaced by `'` to avoid confusing the JSON context).
- The function name and description.
- All parameters already extracted in this call (numeric ones only, to keep the context focused).
- A type hint: `Value for "<param_name>" (<type>): `.


It then calls `constrained_generate` with a validator chosen by parameter type:
 
| Parameter type | Validator | Prefix rule | Completion rule |
|---|---|---|---|
| `number` / `integer` | `params_numbers_validator` | Matches `^[-0-9e.]+$` | Matches `^-?\d+(\.\d+)?$` and ends with whitespace |
| `string` | `params_string_validator` | Starts with `"`, no newline | `"..."` with non-empty content |
| `regex` | `params_regex_validator` | Starts with `"`, no newline, content doesn't start with `.*` | Same as string |
 
For strings, a `starting_token='"'` is injected before generation begins so the model never wastes a step deciding whether to open a quote.
 
After generation, string values have their surrounding quotes stripped, and a `restore_quotes` pass puts back any double quoted words that the model emitted as single quoted (because the input was normalised beforehand).

---

## Design Decisions

- **Unified `constrained_generate` core.** Both function-name selection and parameter extraction go through the same engine. Adding a new parameter type only requires writing a new `(is_valid_prefix, is_complete)`.
- **Validator pairs as callables.** Each validator is a factory that returns `(is_valid_prefix, is_complete)`.
- **Quote normalisation before context building.** The user prompt has `"` replaced with `'` before it is embedded in the JSON-style context. This prevents the model from confusing prompt quotes with JSON string delimiters. A `restore_quotes` function then reconciles the result against the original prompt.
- **Selective `already_done` context.** When extracting the second or later parameter, only numeric values already extracted are shown back to the model. Strings are excluded to avoid the model copying them instead of computing a new value.
- **Number completion via trailing whitespace.** `params_numbers_validator` detects that a number is complete when the generated string matches the float/int pattern *and* ends with whitespace — the model naturally emits a space after a value, which acts as a reliable delimiter without requiring a special stop token.
- **Regex guard against `.*`.** The `params_regex_validator` rejects any candidate where the content (after the opening `"`) starts with `.*`, preventing the model from emitting catch-all patterns that would match everything.
- **Pydantic v2 at the boundary.** `FunctionsFile` and `PromptFile` validate all inputs with custom field validators and a `model_validator` for uniqueness. `format_validation_error` translates Pydantic error locations into human-readable `file#row (field) -> message` lines before the process exits cleanly.

---

## Performance Analysis

| Metric | Result |
|--------|--------|
| JSON validity | 100% — every structural character is injected or constrained |
| Function selection accuracy | ~90%+ on provided test set |
| Speed | ~10–30 s per prompt on CPU |
| All test prompts | <5 minutes on standard hardware |---

---

## Challenges Faced

- **BPE space/newline prefixes.** Hugging Face tokenizers prepend `Ġ` (space) or `Ċ` (newline) to tokens that follow whitespace. The `clean_token` function strips these markers before any prefix check so validators always see plain text.
- **String quote confusion.** Embedding the user prompt inside a JSON like context string risks the model treating prompt quotes as JSON delimiters. Replacing `"` with `'` in the prompt before context building, then restoring with `restore_quotes`, resolves the ambiguity.
- **Regex parameter isolation.** The `regex` parameter needs its own validator because generic string generation would allow patterns like `.*` that trivially match anything. A targeted prefix check rejects those patterns early.
- **Integer vs float coercion.** The same number generator is used for both `number` and `integer` types. The cast is applied after extraction: `int(result)` for `integer`, `float(result)` for `number`.

---

## Testing Strategy

1. **JSON validation.** Output file is parsed with `json.load()` and each entry is cross-checked for required keys (`prompt`, `name`, `parameters`).
2. **Pydantic error paths.** `load_functions` and `load_tests` were tested with: missing input files, malformed JSON, empty arrays, duplicate function names, invalid parameter types, and empty prompt strings.

---

## Example Usage

```bash
$ make run
[1/11] Processing: 'What is the sum of 2 and 3?'
-> f
-> fn
-> fn_
-> fn_a
-> fn_add
-> fn_add_numbers
-> 2
-> 2.
-> 2.0
-> 3
-> 3.
-> 3.0
parameters: {'a': 2.0, 'b': 3.0}


[OK] Results written to data/output/function_calls.json
```

---

## Resources

- [Hugging Face Transformers Docs](https://huggingface.co/docs/transformers)
- [Qwen3 Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic v2 Docs](https://docs.pydantic.dev/latest/)
- [BPE Tokenization explained](https://huggingface.co/learn/nlp-course/chapter6/5)
- [transformers](https://www.youtube.com/watch?v=ZXiruGOCn9s)
- [how llm actually works](https://www.youtube.com/watch?v=NKnZYvZA7w4)
- [what happens inside an llm](https://www.youtube.com/watch?v=wjZofJX0v4M)

### AI Usage
- Help to understand better LLm and how its working behind the scenes
- Help to understand the constrained decoding algorithm
- Suggest edge cases for testing
