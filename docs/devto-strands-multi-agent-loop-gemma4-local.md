---
title: "The ADK Course Creator on Strands Agents and Gemma 4, on a Laptop CPU"
published: false
description: "The multi-agent-loop course creator (researcher, judge, content builder, up to three rounds) ported to Strands Agents over A2A, against Gemma 4 E2B served by llama.cpp on an i7-1360P with no GPU. 8 of 10 runs wrote a course, at a median of 244.8 seconds per run."
tags: gemma, strands, a2a, llamacpp
cover_image: https://raw.githubusercontent.com/xbill9/strands-multi-agent-loop-gemma4-local/main/docs/devto-cover.d52c81b6.jpg
---

The four-agent course creator from the ADK multi-agent codelab runs end to end on a laptop CPU: three Strands Agents servers talking A2A, a Strands graph running the research loop, and Gemma 4 E2B served by llama.cpp on an i7-1360P with no GPU. In 10 runs over five topics it wrote a course 8 times, at a median of 244.8 seconds per run.

The researcher searches Wikipedia, a judge passes or fails the research up to three times, and a content builder writes the course. The original ADK web app drives it unchanged. No cloud account and no API key.

This article provides a step by step guide to porting the ADK multi-agent loop to Strands Agents with A2A 1.x, against a local Gemma 4 E2B on a laptop CPU, then running it ten times and counting what each agent did.

https://github.com/xbill9/strands-multi-agent-loop-gemma4-local

---

#### The Findings

**The loop works on a 2B model with no GPU.** 8 of 10 runs ended with a course, every one starting with a single `#` title and holding 3 to 7 `##` sections, as the content builder's instruction asks. No A2A call failed in the ten runs.

**The judge does real work.** It passed the research on the first round in 3 of 10 runs; 5 runs went to the third round. Its 14 fail verdicts sent the researcher back with feedback, and the researcher's follow-up searches followed it, for example `'specific achievements of the Pax Romana in Roman law engineering infrastructure'`.

**One topic never passed.** "Create a course about the history of the bicycle" failed three rounds in both of its runs, so no course. In one of them the researcher made no search at all and wrote its findings from the model alone.

**Structured output needs an attempt limit on E2B.** 21 of 22 judge replies came back as a JSON verdict. Without a limit, Strands raises `StructuredOutputException` when the model answers in prose after the schema tool is forced, and the A2A call fails. With `structured_output_attempts` set, the judge returns its text and the orchestrator reads it as a fail, the way ADK's `EscalationChecker` did.

**What to do with it.**

- 🟢 Serve each agent with Strands' `A2AServer` and run the loop as a Strands `Graph` of `A2AAgent` nodes.
- 🟢 Give a structured-output agent a `structured_output_attempts` limit on a small local model.
- ⚠️ Expect 1 to 7 minutes per course on a laptop CPU: 101.7 s for the fastest run and 391.7 s for the slowest.
- ⚠️ Released Strands 1.69.0 requires an A2A SDK below 0.4.0; A2A 1.x needs an unmerged pull request (Step 8).

---

#### At This Point You Should Have…

- A Linux machine with 15 GiB of memory; here a Lenovo Yoga 9 with an i7-1360P and no discrete GPU
- llama.cpp built for the CPU (`-DGGML_CUDA=OFF`)
- `python3` 3.14 with `a2a-sdk` 1.3.1
- The exact Q4_0 Gemma 4 E2B GGUF from Hugging Face (Step 2)
- A clone of [strands-multi-agent-loop-gemma4-local](https://github.com/xbill9/strands-multi-agent-loop-gemma4-local)

---

#### Step 1 — The Machine

Every version recorded on the machine at run time:

```plaintext
$ cat docs/evidence/host.txt
python 3.14.7
a2a-sdk                                        1.3.1
fastapi                                        0.168.0
httpx                                          0.29.0
openai                                         3.58.0
strands-agents                                 1.67.0+pr3923.cf4a4aa
uvicorn                                        0.56.0
llama-server fc07d781e MODEL_PATH=/home/xbill/models/gemma-4-E2B-it-qat-q4_0-exact-v2/gemma-4-E2B-it-q4_0-exact.gguf
Model name:                              13th Gen Intel(R) Core(TM) i7-1360P
```

---

#### Step 2 — The Model

[xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf) holds Google's QAT Q4_0 weights for Gemma 4 E2B, repacked into a GGUF on their trained 4-bit grid with both embedding tables at Q4_0 as well. The file is 2,620,370,912 bytes.

```bash
hf download xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf --local-dir ~/models/gemma-4-E2B-it-qat-q4_0-exact-v2
```

---

#### Step 3 — Serving It With llama.cpp

`serve.sh` starts `llama-server` on port 8090 with no GPU layers, a 16,384-token context, Gemma 4's sampling settings as server defaults (temperature 1.0, top-k 64, top-p 0.95) and thinking off:

```bash
llama-server -m gemma-4-E2B-it-q4_0-exact.gguf --alias gemma-4-e2b \
  --host 127.0.0.1 --port 8090 -ngl 0 -c 16384 -fa 1 -t 8 -tb 8 --parallel 1 \
  --jinja --reasoning off --metrics --temp 1.0 --top-k 64 --top-p 0.95
```

`make serve` starts it in the background and waits for `/health`. The three agents share this one server, one request at a time; the loop calls them one after another, so nothing waits on a slot.

---

#### Step 4 — Pointing Strands at the Server

Every agent builds its model the same way. Strands' `OpenAIModel` takes the OpenAI client's arguments, so a `base_url` sends it to llama-server. The subclass asks again, up to twice, when a turn comes back with no text and no tool call, which Gemma 4 E2B sometimes returns after a tool result ([the hello world eval](https://github.com/xbill9/strands-hello-world-gemma4-local) counted 12 in 200 runs without it):

```python
class RetryEmptyOpenAIModel(OpenAIModel):
    async def stream(self, *args, **kwargs):
        tries = 3 if os.environ.get("GEMMA_RETRY_EMPTY", "1") == "1" else 1
        for attempt in range(tries):
            events = [e async for e in super().stream(*args, **kwargs)]
            said = any(
                (e.get("contentBlockDelta", {}).get("delta", {}).get("text") or "").strip()
                or "toolUse" in e.get("contentBlockStart", {}).get("start", {})
                for e in events
            )
            if said or attempt == tries - 1:
                for e in events:
                    yield e
                return


def model() -> OpenAIModel:
    return RetryEmptyOpenAIModel(
        client_args={"base_url": API, "api_key": "local"},  # llama-server checks no key; the client needs one
        model_id=MODEL_ID,
        params={"max_tokens": MAX_TOKENS},
    )
```

`max_tokens` is 4,096, enough for a whole course. The system prompts are the ADK codelab's, word for word.

---

#### Step 5 — The Researcher's Search Tool

ADK's researcher uses `google_search`, a Gemini server-side tool. Here the researcher gets a plain Strands tool that queries the Wikipedia API, which needs no key, and returns the lead section of the top four articles with their URLs:

```python
@tool
def web_search(query: str) -> str:
    """Search Wikipedia and return the lead section of the best-matching articles with their URLs.

    Args:
        query: What to look up.
    """
    r = httpx.get(
        WIKI,
        params={"action": "query", "format": "json", "formatversion": 2, "generator": "search",
                "gsrsearch": query, "gsrlimit": PAGES, "prop": "extracts|info", "inprop": "url",
                "exintro": 1, "explaintext": 1, "exlimit": PAGES},
        headers={"User-Agent": "strands-gemma4-research-loop/0.1"},
        timeout=30,
    )
    r.raise_for_status()
    return format_pages(r.json().get("query", {}).get("pages", []))
```

What the model reads back for `curling`:

```plaintext
## Curling
https://en.wikipedia.org/wiki/Curling
Curling is a sport in which players slide stones on a sheet of ice towards a target area that is segmented into four concentric circles. ...

## World Curling Championships
https://en.wikipedia.org/wiki/World_Curling_Championships
...
Sources:
- https://en.wikipedia.org/wiki/Curling
- https://en.wikipedia.org/wiki/World_Curling_Championships
- https://en.wikipedia.org/wiki/Curling_(disambiguation)
- https://en.wikipedia.org/wiki/Grand_Slam_of_Curling
```

The search takes about half a second; the time goes to the model reading the result.

---

#### Step 6 — The Judge and Its Schema

The judge keeps ADK's `JudgeFeedback` Pydantic model, passed to Strands as `structured_output_model`. Strands offers the schema as a tool; when the model ends a turn without calling it, Strands forces the tool and asks again. If the forced turn still comes back as prose and no limit is set, Strands raises:

```plaintext
strands.types.exceptions.StructuredOutputException: The model did not produce structured output: it neither called the structured output tool nor returned a JSON object.
```

Inside an A2A server that exception fails the call. A `structured_output_attempts` limit turns it into a normal reply: at the limit the agent stops with the model's text. `limits` is an argument of each call, and the A2A executor and the graph make the calls, so the judge is an `Agent` subclass that supplies it:

```python
ATTEMPTS = int(os.environ.get("JUDGE_ATTEMPTS", "3"))


class JudgeAgent(Agent):
    def stream_async(self, *args, limits=None, **kwargs):
        return super().stream_async(*args, limits=limits or {"structured_output_attempts": ATTEMPTS}, **kwargs)
```

In the ten runs, one judge reply of 22 arrived as text, beginning `status='fail'` in Python's repr style. The orchestrator found no JSON verdict in it and counted it as a fail.

---

#### Step 7 — Each Agent on Its Own A2A Server

Each agent file ends with `serve(agent, port)`, which wraps it in Strands' `A2AServer` and adds a `/ping` health check:

```python
def serve(agent: Agent, port: int) -> None:
    import uvicorn
    from strands.multiagent.a2a import A2AServer

    public_url = os.environ.get("PUBLIC_URL", f"http://localhost:{port}/")
    server = A2AServer(agent=agent, host="127.0.0.1", port=port, http_url=public_url, serve_at_root=True)
    app = server.to_fastapi_app()

    @app.get("/ping")
    def ping():
        return {"status": "Healthy"}

    uvicorn.run(app, host="127.0.0.1", port=port)
```

The researcher listens on 8101, the judge on 8102 and the content builder on 8103. `make local` starts all three and the web app on 8100. The judge's agent card:

```json
{
    "name": "judge",
    "description": "Evaluates research findings for completeness and accuracy.",
    "supportedInterfaces": [
        {
            "url": "http://localhost:8102/",
            "protocolBinding": "JSONRPC"
        }
    ],
```

---

#### Step 8 — Strands With A2A 1.x

Released Strands 1.69.0 requires `a2a-sdk<0.4.0`. The A2A 1.x migration is an open pull request, [strands-agents/harness-sdk#3923](https://github.com/strands-agents/harness-sdk/pull/3923). `make install` builds it from its head commit with a version stamp, and with `--no-deps` because Strands pins `watchdog<7`:

```bash
SETUPTOOLS_SCM_PRETEND_VERSION=1.67.0+pr3923.cf4a4aa python3 -m pip install --no-deps \
  "strands-agents @ git+https://github.com/waitasecant/harness-sdk@cf4a4aa54f3a4104ef9a230bbf26c191425128bf#subdirectory=strands-py"
```

The commit contains release 1.67.0. `requirements.txt` lists the rest of Strands' requirements.

---

#### Step 9 — The Loop as a Strands Graph

ADK runs the loop as a `SequentialAgent` over a `LoopAgent` of researcher, judge and an escalation checker. In Strands it is one `Graph` of three remote agents with conditional edges:

```python
def build_graph():
    make = local if os.environ.get("AGENTS", "a2a") == "local" else remote
    b = GraphBuilder()
    for name in PORTS:
        b.add_node(make(name), name)
    b.add_edge("researcher", "judge", condition=researched)
    b.add_edge("judge", "researcher", condition=failed)
    b.add_edge("judge", "content_builder", condition=passed)
    b.add_edge("researcher", "content_builder", condition=passed)
    b.set_entry_point("researcher")
    b.set_max_node_executions(2 * MAX_ROUNDS + 1)
    b.reset_on_revisit(True)
    return b.build()
```

`failed` loops back only while fewer than three judge runs have happened, so the graph ends cleanly after the third fail, as ADK's `max_iterations=3` does. The second edge into the content builder hands it the research itself. Each remote node is an `A2AAgent` with a 900-second HTTP timeout. `AGENTS=local` builds the same three agents in one process, with no A2A.

---

#### Step 10 — A Run in the Terminal

With the server and agents up:

```plaintext
$ make run TOPIC="History of coffee"
cd agents && python3 orchestrator.py History of coffee
status=Status.COMPLETED total_s=124.4 order=['researcher', 'judge', 'content_builder']
  researcher         39.2 s
  judge              16.1 s  round=1 verdict=pass reply='{"status":"pass","feedback":"The provided research summary is comprehensive, well-structured, and covers the essential c'
  content_builder    68.8 s

# The Global Journey of Coffee: From Ethiopian Origins to Specialty Brews

## Table of Contents
```

One search, one pass, then the course.

---

#### Step 11 — The Fail Path

`tests/fail_judge.py` is a judge that fails everything, served on 8112. `make test-fail-a2a` points the orchestrator at it:

```plaintext
$ make test-fail-a2a
status=Status.COMPLETED total_s=84.4 order=['researcher', 'judge', 'researcher', 'judge', 'researcher', 'judge']
  researcher         35.9 s
  judge               8.1 s  round=1 verdict=fail reply='{"status": "fail", "feedback": "Add more detail on the rules."}'
  researcher         14.2 s
  judge               4.3 s  round=2 verdict=fail reply='```json\n{\n"status": "fail",\n"feedback": "Add more detail on the rules."\n}\n```'
  researcher         17.0 s
  judge               4.6 s  round=3 verdict=fail reply='{"status": "fail", "feedback": "Add more detail on the rules."}'

(no course: the judge never passed the research)
```

Three rounds, then a clean stop with no course. The verdict reader takes the JSON out of a fenced block as well.

---

#### Step 12 — The Web UI

The ADK codelab's frontend runs unchanged. `app/main.py` runs the Strands graph and turns its node start and stop events into the same progress and result lines the frontend reads. On http://localhost:8100, "Create a course about the history of the bicycle" produced this course page:

![The course page in the web UI: a table of contents of seven modules on the left and the course title on the right](https://raw.githubusercontent.com/xbill9/strands-multi-agent-loop-gemma4-local/main/docs/ui-bicycle-course.jpg)

---

#### Step 13 — Ten Runs

`eval/run_batch.py` runs five topics twice each over A2A and writes one JSON line per run; `eval/summary.py` counts them:

```plaintext
$ python3 eval/summary.py
runs: 10  env: a2a-sdk 1.3.1, openai 3.58.0, strands-agents 1.67.0+pr3923.cf4a4aa
course written: 8 of 10
remote failures: 0 of 10
rounds per run: {1: 3, 2: 2, 3: 5}
passed in round 1: 3 of 10
judge replies with a JSON verdict: 21 of 22
verdicts: pass 8 of 22, fail 14 of 22, error 0 of 22
researcher calls: 22, web_search calls: 17, runs with no search: 1
course has one H1 first: 8 of 8
course H2 sections: min 3, max 7
course characters: min 4692, median 5242.5, max 6647
total s per run: min 101.7, median 244.8, max 391.7
researcher s per call: n 22, min 16.4, median 41.3, max 144.9
judge s per call: n 22, min 8.9, median 26.9, max 54.8
content_builder s per call: n 8, min 51.2, median 57.9, max 86.7
total s, one-round runs with a course: n 3, median 108.6
```

Per topic:

| Topic | Run 1 | Run 2 |
| :--- | :--- | :--- |
| Curling | pass | fail, fail, pass |
| History of coffee | fail, fail, pass | fail, pass |
| History of the bicycle | fail, fail, fail | fail, fail, fail |
| Photosynthesis | pass | fail, pass |
| The Roman Empire | fail, fail, pass | pass |

A run that passes on the first round takes a median of 108.6 seconds; each extra round adds a researcher and a judge call.

---

#### Step 14 — Where It Stops

Both bicycle runs ended with no course. The judge's feedback in the second run praises the research in the same reply that fails it:

```plaintext
{"status":"fail","feedback":"The proposed course outline is excellent. It demonstrates a high level of rigor by moving beyond simple chronological narrative and explicitly identifying where primary source data (patents, technical specifications) and comparative historical analysis are critically nee
```

The researcher in that run searched five times, the last two with the same query, `'patent drawings 1880s bicycle safety bicycle diamond frame'`. In the first bicycle run it made no search. The judge's bar on this topic is one E2B could not meet in three rounds.

---

#### 🔎 Tip: Count Each Agent's Work From Outside It

Over A2A the orchestrator sees each agent's reply, but the researcher's tool calls stay inside the researcher. The researcher logs one line per search:

```plaintext
INFO:researcher:web_search query='history of coffee' pages=4 secs=0.5
```

The runs are sequential, so `run_batch.py` takes the new log lines after each run as that run's searches, and reads rounds and verdicts from the graph's node events. Every count in Step 13 comes from `summary.py`.

---

#### 🔎 Tip: Run It Beside the Other Course Creators

The ADK version and its other ports use ports 8000 to 8004. This one uses 8100 for the web app, 8101 to 8103 for the agents and 8112 for the stand-in judge, so both can run on one machine. The model server is the only shared resource.

---

#### Compare and Contrast

The same four-agent course creator, three ways:

| | ADK codelab | Strands on Bedrock | Strands on a laptop |
| :--- | :--- | :--- | :--- |
| Model | Gemini | Amazon Nova 2 Lite | Gemma 4 E2B, Q4_0 |
| Search | `google_search` | Nova Web Grounding | Wikipedia API |
| Loop | `LoopAgent` | Strands `Graph` | Strands `Graph` |
| Runs on | Cloud Run | AgentCore Runtime | one CPU |
| Needs | Google Cloud project | AWS account | nothing |

- **Strands on a laptop.** 🟢 Runs with no account, no key and no GPU. 🟢 The ADK prompts and frontend carry over unchanged. ⚠️ A course takes minutes. ❌ One topic in five never passed the judge.

---

#### So, Which One?

For learning how the loop works, this one: every agent, every A2A call and the model are on the machine in front of you, and `make test-fail-a2a` shows the loop's three-round limit in 84.4 seconds. For courses on a deadline, the hosted versions keep the same agents and swap in a larger model; their speed and pass rate were not measured here.

---

#### Summary

The goal of this article was to run the ADK multi-agent course creator on Strands Agents against Gemma 4 E2B on a laptop CPU. The key to the solution was Strands' `A2AServer` and `A2AAgent` on the A2A 1.x pull request, a Strands `Graph` with a three-round limit on its fail edge, and a structured-output attempt limit on the judge. The results were:

- 🟢 8 of 10 runs wrote a course; every course starts with one `#` title and has 3 to 7 `##` sections.
- 🟢 No A2A call failed in the ten runs.
- 🟢 The judge sent research back in 14 of 22 verdicts, and the researcher's next searches followed its feedback.
- ❌ "History of the bicycle" failed three rounds in both runs.
- ⚠️ 21 of 22 judge replies were JSON; the attempt limit keeps the other one from failing the call.
- ⚠️ A median of 244.8 seconds per run; 108.6 for a run that passes the first round.

Scope: one Lenovo Yoga 9 with an i7-1360P and no GPU, llama.cpp `fc07d781e` built for the CPU, Gemma 4 E2B exact Q4_0 GGUF, thinking off, Gemma 4's sampling settings, one request at a time. Strands Agents `1.67.0+pr3923.cf4a4aa`, a2a-sdk 1.3.1, Python 3.14.7, on 2026-12-13. Five topics, two sampled runs each; ten runs is enough to show where the loop goes and too few to rank topics. The researcher searches English Wikipedia's lead sections only. The rig runs on the laptop only; there is no hosted deployment.

The strategy for running the ADK multi-agent loop on Strands Agents with a local Gemma 4 was validated with an incremental step by step approach.

---

#### References

- [strands-multi-agent-loop-gemma4-local on GitHub](https://github.com/xbill9/strands-multi-agent-loop-gemma4-local)
- [multi-agent-loop: the ADK codelab and its code](https://github.com/xbill9/multi-agent-loop)
- [strands-bedrock-research-loop: the same port on Amazon Bedrock](https://github.com/xbill9/strands-bedrock-research-loop)
- [strands-hello-world-gemma4-local: Strands on Gemma 4 from a 4 GB GPU](https://github.com/xbill9/strands-hello-world-gemma4-local)
- [Strands Agents SDK for Python](https://github.com/strands-agents/sdk-python)
- [The A2A 1.x migration pull request for Strands](https://github.com/strands-agents/harness-sdk/pull/3923)
- [Exact Q4_0 Gemma 4 E2B GGUF on Hugging Face](https://huggingface.co/xbill9/gemma-4-E2B-it-qat-q4_0-exact-gguf)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [MediaWiki Action API](https://www.mediawiki.org/wiki/API:Main_page)

Hope you enjoyed it!
