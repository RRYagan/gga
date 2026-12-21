SHELL := /bin/bash
PYTHON ?= .venv/bin/python
# The trained submission entrypoint lives at the repo root; input/ is read-only competition kit.
AGENT_FILE ?= agent.py
GAME ?= off_line
MINUTES ?= 1
OUT ?= work/runs/$(GAME)

# Input stays read-only; the harness module itself resolves its repo to input/.
export GGA_HEADLESS ?= 1
export PYTHONPATH := $(CURDIR):$(CURDIR)/input
export PLAYWRIGHT_BROWSERS_PATH := $(CURDIR)/work/browsers

.PHONY: setup run run-all verify assets clean-work

setup:
	./scripts/setup_local.sh

run:
	$(PYTHON) -m gga.runner --game $(GAME) --agent $(AGENT_FILE) --minutes $(MINUTES) --out $(OUT)

run-all:
	$(PYTHON) -m gga.runner --games all --agent $(AGENT_FILE) --minutes $(MINUTES) --out work/runs/all

verify:
	$(PYTHON) -m gga.assets verify

assets:
	$(PYTHON) -m gga.assets files

clean-work:
	rm -rf work/runs work/traces
