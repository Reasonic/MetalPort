"""The token check against llama-server must not mistake its ban on end tokens for a fault of our kernels."""
import ast
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "validation/gguf/t_older_chips.py"


def functions(*names):
    tree = ast.parse(SCRIPT.read_text())
    space = {}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body, []), str(SCRIPT), "exec"), space)
    return [space[n] for n in names]


def test_tokens_are_compared_up_to_the_end_token():
    same, = functions("same")
    end = 2
    assert same([5, 6, end, 9, 9], [5, 6, end])      # our worker went on after it
    assert not same([5, 7, end, 9, 9], [5, 6, end])
    assert not same([5, 6], [5, 6, end])
    assert not same([5], [])                         # nothing compared is not a pass


def test_reference_tokens_come_from_a_request_without_the_ban():
    text = SCRIPT.read_text()
    assert text.count("ignore_eos=True") == 1 and 'dict(body, ignore_eos=True))["timings"]' in text
    assert 'tokens=post(port, "/completion", body)["tokens"]' in text
