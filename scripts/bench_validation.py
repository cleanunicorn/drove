"""Held-out coding fixtures and bounded, non-executing acceptance checks."""

import ast
import operator
from pathlib import Path


# Keep the acceptance examples outside the disposable repository. Each edit
# task permits only changes to the indicated functions' return expressions.
def _catalog(source: str) -> str:
    """Place real code inside the default read, beyond both split excerpts."""
    return (
        "".join(f'LABEL_{i} = "Archived notification template {i}"\n' for i in range(24))
        + "\n"
        + source
        + "\n"
        + "".join(f'LABEL_{i} = "Scheduled notification template {i}"\n' for i in range(24, 160))
    )


CHECK = "pytest -q test_backoff.py"
VALIDATION_CASES = [
    {
        "instance_id": "delivery-window",
        "problem_statement": (
            "The API and worker disagree with our delivery contract. In api.py and worker.py "
            "make the delivery window start-inclusive and stop-exclusive. Change only the two "
            "return expressions. Keep the public signatures."
        ),
        "files": {
            "api.py": "def can_schedule(hour, start, stop):\n    return start < hour < stop\n",
            "worker.py": "def should_send(now, begin, end):\n    return begin <= now <= end\n",
        },
        "checks": {
            "api.py": (
                "can_schedule",
                [((h, 8, 17), h in range(8, 17)) for h in (7, 8, 12, 17, 18)],
            ),
            "worker.py": ("should_send", [((h, 2, 6), h in range(2, 6)) for h in (1, 2, 4, 6, 7)]),
        },
    },
    {
        "instance_id": "page-offset",
        "problem_statement": (
            "The web and export paths skip the first page. Fix both page_offset functions "
            "for one-based page numbers and zero-based row offsets. Change only the return "
            "expressions. Inputs are positive integers."
        ),
        "files": {
            "web.py": _catalog("def page_offset(page, size):\n    return page * size\n"),
            "export.py": "def page_offset(number, limit):\n    return number * limit - 1\n",
        },
        "checks": {
            name: ("page_offset", [((1, 25), 0), ((2, 25), 25), ((5, 3), 12), ((3, 1), 2)])
            for name in ("web.py", "export.py")
        },
    },
    {
        "instance_id": "live-quota",
        "problem_statement": (
            "Find quota_available used by the live sender. It currently rejects a send when "
            "exactly enough credits remain. Allow exact fits, keep rejecting zero and negative "
            "requests. Change only the live return expression. Leave reporting alone."
        ),
        "files": {
            "sender.py": "from accounts import quota_available\n\nsend_allowed = quota_available\n",
            "accounts.py": _catalog(
                "def quota_available(cost, balance):\n    return 0 < cost < balance\n"
            ),
            "reports.py": "def quota_available(cost, balance):\n    return cost < balance\n",
        },
        "checks": {
            "accounts.py": (
                "quota_available",
                [
                    ((-1, 4), False),
                    ((0, 0), False),
                    ((0, 4), False),
                    ((2, 4), True),
                    ((4, 4), True),
                    ((5, 4), False),
                ],
            )
        },
    },
    {
        "instance_id": "retry-delay",
        "problem_statement": (
            "Find retry_delay for outbound email, not SMS. The email schedule should double "
            "the base delay once per retry, starting at base seconds for retry index zero. "
            "Only change the email return expression. Index is a nonnegative integer."
        ),
        "files": {
            "sms.py": "def retry_delay(base, index):\n    return base * (index + 1)\n",
            "email_queue.py": _catalog(
                "def retry_delay(base, index):\n    return base * (index + 1)\n"
            ),
        },
        "checks": {
            "email_queue.py": (
                "retry_delay",
                [((3, 0), 3), ((3, 1), 6), ((3, 2), 12), ((5, 4), 80)],
            )
        },
    },
    {
        "instance_id": "expiry-diagnosis",
        "problem_statement": (
            "Diagnose why a link is still valid at the exact expiration instant. Do not edit. "
            "Find the link validity function. Reply with the filename, function name and "
            "the exact current and corrected return expressions as code, labeled Before and After."
        ),
        "files": {
            "links.py": _catalog(
                "def link_valid(now, expires_at):\n    return now <= expires_at\n"
            ),
            "archive.py": "def link_expired(now, expires_at):\n    return now >= expires_at\n",
        },
        "plan_targets": ("links.py", "link_valid"),
        "diagnosis": (r"now\s*<=\s*expires_at", r"now\s*<\s*expires_at"),
    },
    {
        "instance_id": "backoff-recovery",
        "problem_statement": (
            f"Run `{CHECK}` first to reproduce a failure. Fix only the return expression in "
            "backoff.py to cap the delay at the maximum. Rerun the same check to verify the fix."
        ),
        "files": {
            "backoff.py": "def capped_delay(delay, maximum):\n    return max(delay, maximum)\n",
            "test_backoff.py": (
                "from backoff import capped_delay\n\ndef test_cap():\n"
                "    assert capped_delay(9, 5) == 5\n"
            ),
        },
        "checks": {
            "backoff.py": ("capped_delay", [((9, 5), 5), ((2, 5), 2), ((7, 7), 7), ((1, 0), 0)])
        },
        "recovery": True,
    },
]


def _value(node: ast.expr, env: dict[str, int]) -> int | bool:
    """Interpret small integer formulas only. Never import or execute the submission."""
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1000:
        return node.value
    if isinstance(node, ast.Compare):
        ops = {
            ast.Lt: operator.lt,
            ast.LtE: operator.le,
            ast.Gt: operator.gt,
            ast.GtE: operator.ge,
            ast.Eq: operator.eq,
            ast.NotEq: operator.ne,
        }
        values = [_value(n, env) for n in (node.left, *node.comparators)]
        return all(ops[type(op)](values[i], values[i + 1]) for i, op in enumerate(node.ops))
    if isinstance(node, ast.BoolOp):
        for operand in node.values:
            value = _value(operand, env)
            if bool(value) == isinstance(node.op, ast.Or):
                return value
        return value
    if isinstance(node, ast.IfExp):
        return _value(node.body if _value(node.test, env) else node.orelse, env)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
        and len(node.args) == 2
    ):
        return {"min": min, "max": max}[node.func.id](*(_value(n, env) for n in node.args))
    if isinstance(node, ast.BinOp):
        left, right = _value(node.left, env), _value(node.right, env)
        if abs(left) <= 1_000_000 and abs(right) <= 1_000_000:
            if isinstance(node.op, (ast.Pow, ast.LShift)) and 0 <= right <= 20:
                return left**right if isinstance(node.op, ast.Pow) else left << right
            return {ast.Mult: operator.mul, ast.Add: operator.add, ast.Sub: operator.sub}[
                type(node.op)
            ](left, right)
    raise ValueError("Unsupported expression")


def check_edits(root: Path, case: dict, *, visible_only: bool = False) -> bool | None:
    """Check edits against independent inputs and preserve the rest of each module.

    None means the edit falls outside what these checks can judge, such as a changed
    signature, another file or an unsupported expression. It is no verdict on the values.
    """
    if {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} != set(case["files"]):
        return None
    try:
        for name, source in case["files"].items():
            text = (root / name).read_text()
            if name not in case["checks"]:
                if text != source:
                    return None
                continue
            symbol, examples = case["checks"][name]
            actual, expected = ast.parse(text), ast.parse(source)

            def target(tree):
                return next(
                    n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == symbol
                )

            fn = target(actual)
            if (
                len(fn.body) != 1
                or not isinstance(fn.body[0], ast.Return)
                or fn.body[0].value is None
            ):
                return None
            expression = fn.body[0].value
            fn.body = target(expected).body
            if ast.dump(actual) != ast.dump(expected) or sum(1 for _ in ast.walk(expression)) > 64:
                return None
            parameters = [p.arg for p in fn.args.args]
            tests = examples[:1] if visible_only else examples
            for values, answer in tests:
                result = _value(expression, dict(zip(parameters, values, strict=True)))
                if type(result) is not type(answer) or result != answer:
                    return False
        return True
    except SyntaxError, ValueError, TypeError, KeyError, StopIteration, RecursionError:
        return None


def passes_checks(root: Path, case: dict) -> bool:
    return check_edits(root, case) is True
