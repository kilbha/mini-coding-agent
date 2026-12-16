"""Tool definitions the coding agent can call, bound to one Sandbox instance."""
from langchain_core.tools import tool

from agent.sandbox import Sandbox


def make_tools(sandbox: Sandbox) -> list:
    @tool
    def list_files() -> str:
        """List every Python file in the repository, one path per line."""
        return "\n".join(sandbox.list_files())

    @tool
    def read_file(path: str) -> str:
        """Read and return the contents of a file, given its path relative to the repo root."""
        try:
            return sandbox.read_file(path)
        except FileNotFoundError:
            return f"ERROR: file not found: {path}"
        except Exception as e:
            return f"ERROR: {e}"

    @tool
    def write_file(path: str, content: str) -> str:
        """Overwrite a file (relative to repo root) with new content. Always write the FULL file contents, not a diff."""
        try:
            sandbox.write_file(path, content)
            return f"wrote {path}"
        except Exception as e:
            return f"ERROR: {e}"

    @tool
    def run_tests() -> str:
        """Run the repository's pytest suite and return PASSED/FAILED plus the raw output."""
        result = sandbox.run_tests()
        status = "PASSED" if result.passed else "FAILED"
        return f"{status}\n{result.output}"

    return [list_files, read_file, write_file, run_tests]
