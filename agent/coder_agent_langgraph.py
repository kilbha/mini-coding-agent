"""Same coding agent as coder_agent.py, rebuilt on LangGraph's StateGraph.

Built node-by-node (not the `create_react_agent` one-liner) so the graph
structure is explicit and explainable:

    agent --(has tool_calls?)--> tools --> agent --(no tool_calls)--> END

This is the exact same ReAct loop as the hand-written version in
coder_agent.py, just expressed as a graph instead of a Python for-loop.
Comparing the two files is the clearest way to explain what a framework
like LangGraph is actually buying you (explicit state typing, built-in
message-list handling, composability) versus what it's hiding.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, MessagesState, StateGraph

from agent.coder_agent import MODEL, SYSTEM_PROMPT
from agent.sandbox import Sandbox
from agent.tools import make_tools

MAX_ITERS = 8


def build_graph(sandbox: Sandbox, model: str = MODEL):
    tools = make_tools(sandbox)
    tools_by_name = {t.name: t for t in tools}
    llm = ChatGroq(model=model, temperature=0).bind_tools(tools)

    def agent_node(state: MessagesState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    def tools_node(state: MessagesState):
        last = state["messages"][-1]
        outputs = []
        for call in last.tool_calls:
            tool_fn = tools_by_name[call["name"]]
            result = tool_fn.invoke(call["args"])
            outputs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        return {"messages": outputs}

    def should_continue(state: MessagesState):
        last = state["messages"][-1]
        return "tools" if last.tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_coder_agent_langgraph(repo_path: str, model: str = MODEL, verbose: bool = True):
    with Sandbox(repo_path) as sb:
        app = build_graph(sb, model)
        initial_state = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content="The test suite is failing. Please fix the repository."),
            ]
        }
        # recursion_limit bounds total graph steps the same way MAX_ITERS
        # bounds the manual loop's for-range.
        final_state = app.invoke(initial_state, config={"recursion_limit": MAX_ITERS * 2 + 2})

        if verbose:
            for msg in final_state["messages"]:
                if getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        print(f"[tool_call] {call['name']}({call['args']})")
                elif isinstance(msg, ToolMessage):
                    preview = str(msg.content).replace("\n", " ")[:160]
                    print(f"[tool_result] -> {preview}")
                elif msg.content:
                    print(f"[{msg.__class__.__name__}] {msg.content}")

        final = sb.run_tests()
        diff = sb.diff()
        return final.passed, diff


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    load_dotenv(os.path.join(here, "..", ".env"))
    repo = os.path.join(here, "..", "toy_repo")

    passed, diff = run_coder_agent_langgraph(repo)

    print("\n=== RESULT (LangGraph) ===")
    print("tests passed:", passed)
    print("\n=== DIFF ===")
    print(diff or "(no changes)")
