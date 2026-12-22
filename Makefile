SHELL := /bin/sh
.DEFAULT_GOAL := check
UV_RUN ?= uv run --locked
PRAIRIELEARN_PATH ?=

.PHONY: deps deps-install check test test-e2e validate vendor-verify release-dry-run release-build release-push

deps: deps-install
	$(UV_RUN) pl-vendor sync

deps-install:
	uv sync --locked
	pnpm install --frozen-lockfile

check: vendor-verify test test-e2e validate
	$(UV_RUN) ruff format --check elements questions scripts serverFilesCourse/pl_symbolic_matrix_input serverFilesCourse/tests
	$(UV_RUN) pyright

test:
	$(UV_RUN) pytest elements serverFilesCourse/tests

test-e2e:
	$(UV_RUN) pl-e2e-test run --question-path questions --seed-count 2 $(if $(PRAIRIELEARN_PATH),--prairielearn-path "$(PRAIRIELEARN_PATH)")

validate:
	$(UV_RUN) python scripts/validate_metadata.py
	pnpm exec htmlmustache check
	pnpm exec prairielearn-navigator check

vendor-verify:
	$(UV_RUN) pl-vendor check installed

release-dry-run:
	$(UV_RUN) pl-vendor release build --dry-run

release-build:
	$(UV_RUN) pl-vendor release build

release-push: release-build
	revision=$$(git rev-parse refs/heads/release) && \
		git push origin "refs/heads/release:refs/tags/vendor-release/$$revision"
	$(UV_RUN) pl-vendor release build --push
