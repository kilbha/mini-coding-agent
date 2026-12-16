"""The core coding agent: an explicit ReAct loop (reason -> act -> observe -> repeat).

Written by hand rather than hidden inside a framework so each step is visible:
  1. Ask the LLM what to do next, given the conversation so far.
  2. If it requested a tool call, run it against the sandbox and feed the result back.
  3. If it replied with plain text instead, it has decided it's done.
  4. Stop after MAX_ITERS either way, so a confused agent can't loop forever.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from agent.sandbox import Sandbox
from agent.tools import make_tools

SYSTEM_PROMPT = """You are an autonomous coding agent. You are given a Python repository \
with a failing test suite.

Your job: find the bug(s) and fix them so all tests pass, making the smallest possible change.

Process:
1. Call run_tests first to see what is failing.
2. Use list_files / read_file to find the relevant source file(s).
3. Use write_file to apply a fix (always write the full file contents).
4. Call run_tests again to confirm your fix worked.
Repeat until all tests pass. Once they pass, reply with plain text (no tool call) \
summarizing what you changed and why.
"""

MAX_ITERS = 8
MODEL = "openai/gpt-oss-120b"


def run_coder_agent(repo_path: str, model: str = MODEL, verbose: bool = True):
    with Sandbox(repo_path) as sb:
        tools = make_tools(sb)
        tools_by_name = {t.name: t for t in tools}
        llm = ChatGroq(model=model, temperature=0).bind_tools(tools)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content="The test suite is failing. Please fix the repository."),
        ]

        for i in range(1, MAX_ITERS + 1):
            response = llm.invoke(messages)
            messages.append(response)

            if not response.tool_calls:
                if verbose:
                    print(f"[iter {i}] agent finished:\n{response.content}\n")
                break

            for call in response.tool_calls:
                tool_fn = tools_by_name[call["name"]]
                result = tool_fn.invoke(call["args"])
                if verbose:
                    preview = str(result).replace("\n", " ")[:160]
                    print(f"[iter {i}] {call['name']}({call['args']}) -> {preview}")
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        else:
            if verbose:
                print(f"[stopped] hit MAX_ITERS={MAX_ITERS} without the agent declaring done")

        final = sb.run_tests()
        diff = sb.diff()
        return final.passed, diff


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    load_dotenv(os.path.join(here, "..", ".env"))
    repo = os.path.join(here, "..", "toy_repo")

    passed, diff = run_coder_agent(repo)

    print("\n=== RESULT ===")
    print("tests passed:", passed)
    print("\n=== DIFF ===")
    print(diff or "(no changes)")
