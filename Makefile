# The multi-agent-loop course creator on Strands Agents, against Gemma 4 E2B on this laptop's CPU (llama.cpp).
.PHONY: all help install serve stop local local-inproc down run run-inproc test test-fail test-fail-a2a lint format clean

TOPIC ?= Curling
# Strands with A2A 1.x (strands-agents/harness-sdk PR #3923, head on 2026-12-13), built from a git commit. The
# version stamp keeps pip from reading it as 0.1.dev; the commit contains python/v1.67.0.
STRANDS := strands-agents @ git+https://github.com/waitasecant/harness-sdk@cf4a4aa54f3a4104ef9a230bbf26c191425128bf\#subdirectory=strands-py

all: help

help:
	@echo "make install       packages into the active python3 (no venv)"
	@echo "make serve         Gemma 4 E2B on the CPU, llama-server on :8090, in the background"
	@echo "make stop          stop that llama-server"
	@echo "make local         three A2A agents (:8101-8103) and the web app; UI at http://localhost:8100"
	@echo "make local-inproc  the web app with the agents in its own process (no A2A)"
	@echo "make down          stop the agents and the web app"
	@echo "make run [TOPIC=]  one run in the terminal, over A2A (needs make local)"
	@echo "make run-inproc    one run in the terminal, agents in process"
	@echo "make test          offline tests"
	@echo "make test-fail     fail path: a judge that always fails; loop stops after 3 rounds (in process)"
	@echo "make test-fail-a2a the same over A2A, with the stand-in judge on :8112 (needs make serve)"
	@echo "make lint | format | clean"

install:
	python3 -m pip install -r requirements.txt
	SETUPTOOLS_SCM_PRETEND_VERSION=1.67.0+pr3923.cf4a4aa python3 -m pip install --no-deps "$(STRANDS)"

serve:
	mkdir -p logs
	$$(command -v setsid) nohup ./serve.sh > logs/server.log 2>&1 < /dev/null & echo $$! > logs/server.pid
	@for i in $$(seq 120); do curl -sf localhost:8090/health >/dev/null && echo "gemma-4-e2b up on :8090" && exit 0; sleep 1; done; echo "server not up, see logs/server.log"; exit 1

stop:
	-[ -f logs/server.pid ] && kill $$(cat logs/server.pid) && rm -f logs/server.pid

local:
	infra/local.sh up

local-inproc:
	infra/local.sh up local

down:
	infra/local.sh down

run:
	cd agents && python3 orchestrator.py $(TOPIC)

run-inproc:
	cd agents && AGENTS=local python3 orchestrator.py $(TOPIC)

test:
	python3 -m unittest discover -s tests -v

test-fail:
	cd agents && AGENTS=local FAIL_JUDGE=1 python3 orchestrator.py $(TOPIC)

test-fail-a2a:
	infra/local.sh up stub
	cd agents && JUDGE_URL=http://localhost:8112/ python3 orchestrator.py $(TOPIC)

lint:
	ruff check agents app tests
	ruff format --check agents app tests
	bash -n serve.sh infra/local.sh

format:
	ruff format agents app tests

clean:
	rm -rf .run agents/__pycache__ app/__pycache__ tests/__pycache__ .ruff_cache
