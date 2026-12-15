"""Offline tests of the empty-turn retry in agents/common.py. No model, no network."""

import asyncio
import os
import sys
import unittest
from unittest import mock

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agents")
)
from strands.models.openai import OpenAIModel  # noqa: E402

import common  # noqa: E402

EMPTY = [{"messageStart": {"role": "assistant"}}, {"messageStop": {}}]
TEXT = [{"contentBlockDelta": {"delta": {"text": "Here is the research."}}}]
BLANK_TEXT = [{"contentBlockDelta": {"delta": {"text": "  \n"}}}]
TOOL = [{"contentBlockStart": {"start": {"toolUse": {"name": "google_search"}}}}]


def run(turns, retry="1"):
    """Drive common.model() against a stand-in OpenAIModel.stream that plays one scripted turn per call."""
    calls = []

    async def stream(self, *args, **kwargs):
        calls.append(1)
        for e in turns[len(calls) - 1]:
            yield e

    async def collect():
        return [e async for e in common.model().stream([])]

    with (
        mock.patch.object(OpenAIModel, "stream", stream),
        mock.patch.dict(os.environ, {"GEMMA_RETRY_EMPTY": retry}),
    ):
        return asyncio.run(collect()), len(calls)


class Retry(unittest.TestCase):
    def test_text_on_first_try_is_passed_through(self):
        self.assertEqual(run([TEXT]), (TEXT, 1))

    def test_tool_call_counts_as_a_reply(self):
        self.assertEqual(run([TOOL]), (TOOL, 1))

    def test_empty_turn_is_asked_again(self):
        self.assertEqual(run([EMPTY, TEXT]), (TEXT, 2))

    def test_whitespace_only_text_is_empty(self):
        self.assertEqual(run([BLANK_TEXT, TOOL]), (TOOL, 2))

    def test_three_empty_turns_return_the_last(self):
        self.assertEqual(run([EMPTY, EMPTY, EMPTY]), (EMPTY, 3))

    def test_retry_off_asks_once(self):
        self.assertEqual(run([EMPTY, TEXT], retry="0"), (EMPTY, 1))


class Model(unittest.TestCase):
    def test_model_points_at_local_gemma(self):
        m = common.model()
        self.assertIsInstance(m, common.RetryEmptyOpenAIModel)
        self.assertEqual(m.get_config()["model_id"], common.MODEL_ID)
        self.assertEqual(m.get_config()["params"], {"max_tokens": common.MAX_TOKENS})


if __name__ == "__main__":
    unittest.main()
