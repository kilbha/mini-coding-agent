"""Entry point used by the GitHub Actions workflow, not for local use.

Runs the LangGraph coding agent against whatever repo it's pointed at
(the checked-out PR branch, in CI) and writes a markdown file describing
the suggested fix. The workflow posts that file as a PR comment -- the
agent never commits or pushes anything itself.
"""
import argparse
import sys

from agent.coder_agent_langgraph import run_coder_agent_langgraph


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_path")
    parser.add_argument("--output", default="agent_suggestion.md")
    args = parser.parse_args()

    passed, diff = run_coder_agent_langgraph(args.repo_path, verbose=True)

    lines = ["## 🤖 Agentic fix suggestion", ""]
    lines.append(
        "This PR's tests are failing. An autonomous agent attempted a fix "
        "in an isolated sandbox. **Nothing has been applied to this branch "
        "-- review the suggestion below and apply it yourself if it looks right.**"
    )
    lines.append("")
    lines.append(f"**Tests passing after the suggested fix:** {'✅ yes' if passed else '❌ still failing'}")
    lines.append("")
    if diff.strip():
        lines.append("```diff")
        lines.append(diff.rstrip())
        lines.append("```")
    else:
        lines.append("_The agent made no changes._")

    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
