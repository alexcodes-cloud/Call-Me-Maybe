run:
	@clear
	@uv run python -m src

install:
	@clear
	@echo "\033[1;36mInstalling dependencies...\033[0m"
	@uv sync

debug:
	@clear
	@echo "\033[1;35mStarting debug mode 🕵️...\033[0m"
	@uv run python -m pdb -m src

clean:
	@rm -rf src/__pycache__ llm_sdk/__pycache__ .mypy_cache .pytest_cache
	@clear
	@echo "\033[1;31mProject cleaned 🧹!\033[0m"

lint:
	@clear
	@echo "\033[1;34mRunning lint checks 🔎...\033[0m"
	@flake8 src
	@mypy src --follow-imports=silent --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
	@echo "\033[1;32mLint passed ✅!\033[0m"

.PHONY: install run debug clean lint
