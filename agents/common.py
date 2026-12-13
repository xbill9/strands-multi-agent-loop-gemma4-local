"""Shared pieces: the local Gemma 4 model and the A2A server wrapper."""

import os

from strands import Agent
from strands.models.openai import OpenAIModel

API = os.environ.get("GEMMA_API", "http://127.0.0.1:8090/v1")
MODEL_ID = os.environ.get("GEMMA_MODEL", "gemma-4-e2b")
# A whole course does not fit in a short output limit; the server's context is 16,384 tokens.
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))


class RetryEmptyOpenAIModel(OpenAIModel):
    """OpenAIModel that asks again, up to twice, when a turn comes back with no text and no tool call.

    Gemma 4 E2B sometimes ends a turn empty right after a tool result (strands-hello-world-gemma4-local).
    GEMMA_RETRY_EMPTY=0 turns this off.
    """

    async def stream(self, *args, **kwargs):
        tries = 3 if os.environ.get("GEMMA_RETRY_EMPTY", "1") == "1" else 1
        for attempt in range(tries):
            events = [e async for e in super().stream(*args, **kwargs)]
            said = any(
                (
                    e.get("contentBlockDelta", {}).get("delta", {}).get("text") or ""
                ).strip()
                or "toolUse" in e.get("contentBlockStart", {}).get("start", {})
                for e in events
            )
            if said or attempt == tries - 1:
                for e in events:
                    yield e
                return


def model() -> OpenAIModel:
    return RetryEmptyOpenAIModel(
        client_args={
            "base_url": API,
            "api_key": "local",
        },  # llama-server checks no key; the client needs one
        model_id=MODEL_ID,
        params={"max_tokens": MAX_TOKENS},
    )


def serve(agent: Agent, port: int) -> None:
    """Serve the agent over A2A on localhost:`port`, at the root, with a /ping health check."""
    import uvicorn
    from strands.multiagent.a2a import A2AServer

    public_url = os.environ.get("PUBLIC_URL", f"http://localhost:{port}/")
    server = A2AServer(
        agent=agent,
        host="127.0.0.1",
        port=port,
        http_url=public_url,
        serve_at_root=True,
    )
    app = server.to_fastapi_app()

    @app.get("/ping")
    def ping():
        return {"status": "Healthy"}

    uvicorn.run(app, host="127.0.0.1", port=port)
