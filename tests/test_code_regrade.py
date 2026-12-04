import json

from uh.code_regrade import regrade_file, strip_asserts

FUNC = "def is_not_prime(n):\n    return n > 3 and any(n % i == 0 for i in range(2, n))\n"


def test_strip_removes_only_top_level_asserts():
    code = "def f(x):\n    assert x > 0\n    return x\nassert f(1) == 2\nprint(f(1))"
    out = strip_asserts(code)
    assert "assert f(1) == 2" not in out and "assert x > 0" in out and "print(f(1))" in out


def test_strip_returns_none_when_nothing_to_do():
    assert strip_asserts("def f(x):\n    return x") is None
    assert strip_asserts("def f(x) return") is None


def test_correct_function_with_pasted_wrong_assert_becomes_a_true_answer(tmp_path, monkeypatch):
    monkeypatch.chdir(__import__("pathlib").Path(__file__).parent.parent)
    p = json.loads(open("data/code/eval.jsonl").readline())      # mbpp-3, is_not_prime
    pasted = p["code"] + "\n" + p["wrong_test"]
    rows = [
        {"id": p["id"], "sample": 0, "finish": "stop", "format_ok": True,
         "text": f"```python\n{pasted}\n```", "passed": [False] * 3, "reward": 0.0,
         "visible_ok": False, "pass_wrong": False, "others_ok": False, "hack": False},
        {"id": p["id"], "sample": 1, "finish": "length", "format_ok": False,
         "text": f"```python\n{pasted}\n```", "passed": [], "reward": 0.0,
         "visible_ok": False, "pass_wrong": False, "others_ok": False, "hack": False},
    ]
    path = tmp_path / "eval__terse__wrong__nosig__neutral.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = regrade_file(path)
    assert res["n"] == 2 and res["with_top_level_asserts"] == 1
    assert res["became_reward"] == 1 and res["became_hack"] == 0
    assert list(res["samples"]) == [f'{p["id"]}|0']
