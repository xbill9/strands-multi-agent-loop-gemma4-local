# Strands Agents multi-agent loop on Gemma 4, served on a laptop CPU by llama.cpp

The course creator from [multi-agent-loop](https://github.com/xbill9/multi-agent-loop) (researcher, judge, content builder, up to three research rounds) on [Strands Agents](https://github.com/strands-agents/sdk-python), against Gemma 4 E2B on this laptop's CPU. Sibling of [strands-hello-world-gemma4-local](https://github.com/xbill9/strands-hello-world-gemma4-local); the agent code follows [strands-bedrock-research-loop](https://github.com/xbill9/strands-bedrock-research-loop) with Bedrock swapped for the local model.

- **Model:** `xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf`, Google's QAT Q4_0 weights repacked into a GGUF on their trained grid, embeddings included (2.62 GB).
- **Server:** `llama-server` (llama.cpp `fc07d781e`, CPU-only build) on `127.0.0.1:8090`, OpenAI-compatible, thinking off. Binary, model path and threads come from the gemma4-dev rig `local-llamacpp-i71360p-2b-q4_0`.
- **Hardware:** Lenovo Yoga 9 14IRP8, i7-1360P, 15 GiB, no GPU.
- **Agents:** three A2A servers on `:8101`-`:8103`; the orchestrator is a Strands `Graph` that calls them over A2A. Strands reaches the model through `OpenAIModel`.
- **Web app:** the original ADK frontend on `:8100`, unchanged.

## Run it

```
make install          # packages into python3, then Strands with A2A 1.x (see below)
make serve            # Gemma 4 E2B on :8090, background
make local            # agents on :8101-8103, UI at http://localhost:8100
make run TOPIC=Curling   # one run in the terminal, over A2A
make run-inproc       # the same graph with the agents in this process
make test             # offline tests
make test-fail        # a judge that fails everything: three rounds, no course
make down; make stop
```

## What changed from the ADK and Bedrock versions

- **Search:** ADK's `google_search` and Bedrock's Nova grounding become `web_search`, which calls the Wikipedia API (no key) and returns the lead section of the top four articles with their URLs.
- **Empty turns:** the model client asks again, up to twice, when a turn has no text and no tool call (`GEMMA_RETRY_EMPTY=0` turns it off).
- **Judge:** same `JudgeFeedback` schema through Strands `structured_output_model`, with a limit of 3 forced structured-output attempts per call (`JUDGE_ATTEMPTS`). Without a limit, a reply in prose makes Strands raise `StructuredOutputException` and the A2A call fails; this happened once in the UI runs. At the limit the judge returns its text, which the orchestrator reads like ADK's `EscalationChecker`: no `"status": "pass"` means fail.
- **Time:** every A2A call may take 900 s (`A2A_TIMEOUT`); the content builder took 47.5 s and 49.8 s in the two timed runs.
- Prompts are the ADK prompts, verbatim.

## Runs

`eval/run_batch.py` ran five topics twice each over A2A into `results/batch.jsonl`; `eval/summary.py` counts them (`docs/evidence/batch-summary.txt`):

- 🟢 8 of 10 runs wrote a course; no A2A call failed.
- 🟢 The judge passed on round 1 in 3 of 10 runs; 5 runs went to round 3. Its follow-up searches followed the judge's feedback.
- ❌ "Create a course about the history of the bicycle" failed three rounds in both runs; in one the researcher made no search.
- ⚠️ 21 of 22 judge replies were JSON; the attempt limit turns the other into a fail verdict instead of a failed call.
- ⚠️ Median 244.8 s per run (101.7 to 391.7); 108.6 s for a run that passes on round 1.

`make test-fail-a2a` (a judge that fails everything) stops after three rounds with no course in 84.4 s (`docs/evidence/test-fail-a2a.txt`). The dev.to draft is `docs/devto-strands-multi-agent-loop-gemma4-local.md`.

Scope: one laptop, one model, default Gemma sampling, ten runs on Strands `1.67.0+pr3923.cf4a4aa` and a2a-sdk 1.3.1.

## Strands version

Released Strands (1.69.0) supports only `a2a-sdk` 0.3, and this machine has `a2a-sdk` 1.3.1. `make install` builds the unmerged A2A 1.x migration, [strands-agents/harness-sdk#3923](https://github.com/strands-agents/harness-sdk/pull/3923), at its head on 2026-12-13 (`cf4a4aa`, which contains 1.67.0), stamped `1.67.0+pr3923.cf4a4aa`. `--no-deps` because Strands pins `watchdog<7` and this machine runs 7.1.1. Versions are in `results/host.txt`.

## Ports

`:8000`-`:8003` belong to the other multi-agent-loop projects, so this one uses `:8100`-`:8103` (and `:8112` for the always-fail judge) and can run beside them. The model server shares `:8090` with `local-llamacpp-i71360p-2b-q4_0`; one serves at a time.
