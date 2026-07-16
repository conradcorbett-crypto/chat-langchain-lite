"""Regression check: root runs must carry thread_id + model metadata.

Invokes the agent with a thread_id and captures the traced run tree via a
local tracer (no network), then asserts the root run's metadata carries the
keys the Threads view and per-model/demo filtering depend on. Guards against
the config metadata built by ``agent._config`` silently not landing on the
persisted root run.

Usage:
    python -m scripts.check_root_metadata
"""

import itertools
import sys

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tracers.base import BaseTracer

import agent.agent as agent_mod

REQUIRED_ROOT_KEYS = ("demo", "demo_type", "model", "thread_id")


class _CaptureTracer(BaseTracer):
    def __init__(self):
        super().__init__()
        self.roots = []

    def _persist_run(self, run):
        if run.parent_run_id is None:
            self.roots.append(run)


def main() -> int:
    # Swap in a fake chat model so the check runs offline and deterministically.
    fake = GenericFakeChatModel(messages=itertools.cycle([AIMessage(content="ok")]))
    agent_mod.build_agent = lambda: create_agent(
        model=fake, tools=[], system_prompt="sys"
    )

    tracer = _CaptureTracer()
    agent_mod.build_agent().invoke(
        agent_mod._user_msg("what is langsmith"),
        {**agent_mod._config("thread-check"), "callbacks": [tracer]},
    )

    if not tracer.roots:
        print("FAIL: no root run captured")
        return 1

    metadata = tracer.roots[0].extra.get("metadata") or {}
    missing = [k for k in REQUIRED_ROOT_KEYS if k not in metadata]
    if missing:
        print(f"FAIL: root run metadata missing {missing} (got {metadata})")
        return 1
    if metadata["thread_id"] != "thread-check":
        print(f"FAIL: thread_id not propagated (got {metadata['thread_id']!r})")
        return 1

    print("OK: root run carries", {k: metadata[k] for k in REQUIRED_ROOT_KEYS})
    return 0


if __name__ == "__main__":
    sys.exit(main())
