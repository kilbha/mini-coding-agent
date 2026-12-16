import os

from agent.sandbox import PathEscapeError, Sandbox

TOY_REPO = os.path.join(os.path.dirname(__file__), "..", "..", "toy_repo")


def test_seeded_bugs_fail_then_fix_passes():
    with Sandbox(TOY_REPO) as sb:
        result = sb.run_tests()
        assert not result.passed
        assert "test_multiply" in result.output

        fixed = sb.read_file("calculator/ops.py").replace(
            "    # BUG: should multiply, currently adds\n    return a + b",
            "    return a * b",
        ).replace(
            "    # BUG: divides by 100 twice, so a 10% discount removes 0.1% of the price\n"
            "    return price - (price * percent_off / 100 / 100)",
            "    return price - (price * percent_off / 100)",
        )
        sb.write_file("calculator/ops.py", fixed)

        result = sb.run_tests()
        assert result.passed
        assert "calculator/ops.py" in sb.diff()


def test_write_file_cannot_escape_sandbox():
    with Sandbox(TOY_REPO) as sb:
        try:
            sb.write_file("../../etc/passwd", "pwned")
            assert False, "expected PathEscapeError"
        except PathEscapeError:
            pass


def test_sandbox_cleans_up_worktree():
    with Sandbox(TOY_REPO) as sb:
        worktree_dir = sb.worktree_dir
        assert os.path.isdir(worktree_dir)
    assert not os.path.isdir(worktree_dir)
