"""Small formulas for components with options: "width / 2 - 5 cm", "if(height > 2.4, 3, 2)". No Qt.

Read by our own parser: nothing is ever handed to Python to run, so a component from a stranger can't do more than
arithmetic. Lengths are metres; a number can carry a unit (900 mm, 1.2 m, 6 ft). Angles are degrees. True is 1, false
is 0. Names don't mind capitals.
"""
from __future__ import annotations

import math
import re

UNITS = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}
MAX_TEXT = 2000
MAX_LEVEL = 40

_TOKEN = re.compile(r'\s*(?:(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)'
                    r'|"([^"]*)"|(<=|>=|<>|!=|==|[-+*/^%()<>=,&]))')


class FormulaError(ValueError):
    """What is wrong with a formula, in plain words."""


def number(v, what: str = "this") -> float:
    """*v* as a number; FormulaError when it is a text."""
    if isinstance(v, (int, float)):
        return float(v)
    raise FormulaError(f'{what} should be a number, not "{v}"')


def _round(x, digits=0.0) -> float:
    k = 10.0 ** max(-12, min(12, int(digits)))
    return math.copysign(math.floor(abs(x) * k + 0.5 + 1e-9), x) / k  # 2.5 -> 3, as people round


def _step(x, step) -> float:
    if step <= 0:
        raise FormulaError("the step must be more than 0")
    return _round(x / step) * step


def _mod(a, b) -> float:
    if b == 0:
        raise FormulaError("it divides by 0")
    return a - b * math.floor(a / b)


# name: (function of numbers, fewest, most arguments)
FUNCTIONS = {
    "min": (min, 1, 50), "max": (max, 1, 50), "round": (_round, 1, 2), "nearest": (_step, 2, 2),
    "floor": (lambda x: float(math.floor(x + 1e-9)), 1, 1), "ceil": (lambda x: float(math.ceil(x - 1e-9)), 1, 1),
    "abs": (abs, 1, 1), "sqrt": (math.sqrt, 1, 1), "mod": (_mod, 2, 2),
    "sin": (lambda x: math.sin(math.radians(x)), 1, 1), "cos": (lambda x: math.cos(math.radians(x)), 1, 1),
    "tan": (lambda x: math.tan(math.radians(x)), 1, 1), "asin": (lambda x: math.degrees(math.asin(x)), 1, 1),
    "acos": (lambda x: math.degrees(math.acos(x)), 1, 1), "atan": (lambda x: math.degrees(math.atan(x)), 1, 1),
    "and": (lambda *a: float(all(a)), 1, 50), "or": (lambda *a: float(any(a)), 1, 50),
    "not": (lambda x: float(not x), 1, 1),
}
CONSTANTS = {"pi": math.pi, "true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}


def _tokens(text: str) -> list:
    if len(text) > MAX_TEXT:
        raise FormulaError("the formula is too long")
    out, at = [], 0
    text = text.rstrip()
    while at < len(text):
        m = _TOKEN.match(text, at)
        if m is None:
            raise FormulaError(f'"{text[at:].strip()[:12]}" can\'t be read')
        num, name, string, mark = m.groups()
        out.append(("n", float(num)) if num is not None else ("w", name.lower()) if name is not None
                   else ("s", string) if string is not None else ("m", mark))
        at = m.end()
    return out


class Formula:
    """A formula that was read once and can be worked out many times: ``value(look)``, where ``look(name)`` gives
    the value of a name (a number or a text) or raises KeyError."""

    def __init__(self, text):
        self.text = str(text).strip().removeprefix("=").strip()
        self._toks, self._at = _tokens(self.text), 0
        if not self._toks:
            raise FormulaError("it is empty")
        self.tree = self._compare(0)
        if self._at != len(self._toks):
            raise FormulaError(f'"{self._toks[self._at][1]}" is not expected there')

    # ------------------------------------------------------------------ reading
    def _peek(self, *marks):
        t = self._toks[self._at] if self._at < len(self._toks) else (None, None)
        return t[1] if t[0] == "m" and t[1] in marks else None

    def _need(self, mark):
        if self._peek(mark) is None:
            raise FormulaError(f'a "{mark}" is missing')
        self._at += 1

    def _left(self, level, inner, *marks):
        a = inner(level)
        while (op := self._peek(*marks)) is not None:
            self._at += 1
            a = (op, a, inner(level))
        return a

    def _compare(self, level):
        if level > MAX_LEVEL:
            raise FormulaError("too many brackets inside each other")
        return self._left(level, self._join, "=", "==", "<>", "!=", "<", ">", "<=", ">=")

    def _join(self, level):
        return self._left(level, self._sum, "&")

    def _sum(self, level):
        return self._left(level, self._times, "+", "-")

    def _times(self, level):
        return self._left(level, self._sign, "*", "/", "%")

    def _sign(self, level):
        minus = False
        while (op := self._peek("-", "+")) is not None:
            self._at += 1
            minus ^= op == "-"
        a = self._power(level)
        return ("neg", a) if minus else a

    def _power(self, level):
        a = self._atom(level)
        if self._peek("^") is not None:
            self._at += 1
            if level > MAX_LEVEL:
                raise FormulaError("too many powers of powers")
            return "^", a, self._sign(level + 1)
        return a

    def _atom(self, level):
        if self._at >= len(self._toks):
            raise FormulaError("it stops too early")
        kind, v = self._toks[self._at]
        self._at += 1
        if kind == "n":
            t = self._toks[self._at] if self._at < len(self._toks) else (None, None)
            if t[0] == "w" and t[1] in UNITS:
                self._at += 1
                return "n", v * UNITS[t[1]]
            return "n", v
        if kind == "s":
            return "s", v
        if kind == "w":
            if self._peek("(") is None:
                return "w", v
            self._at += 1
            args = []
            if self._peek(")") is None:
                args.append(self._compare(level + 1))
                while self._peek(",") is not None:
                    self._at += 1
                    args.append(self._compare(level + 1))
            self._need(")")
            if v == "if":
                if len(args) != 3:
                    raise FormulaError("if needs three things: if(question, when yes, when no)")
                return "if", args
            if v not in FUNCTIONS:
                raise FormulaError(f'there is no function "{v}"')
            _fn, low, high = FUNCTIONS[v]
            if not low <= len(args) <= high:
                raise FormulaError(f"{v} needs {low if low == high else f'at least {low}'} "
                                   f"number{'' if low == 1 else 's'}")
            return "call", v, args
        if v == "(":
            a = self._compare(level + 1)
            self._need(")")
            return a
        raise FormulaError(f'"{v}" is not expected there')

    # ------------------------------------------------------------------ working out
    def names(self) -> set:
        """The names it uses."""
        out, stack = set(), [self.tree]
        while stack:
            t = stack.pop()
            if isinstance(t, list):
                stack += t
            elif isinstance(t, tuple):
                if t[0] == "w":
                    out.add(t[1])
                elif t[0] not in ("n", "s"):
                    stack += [x for x in t[1:] if isinstance(x, (tuple, list))]
        return out - set(CONSTANTS)

    def value(self, look=None):
        """A number or a text. FormulaError when it can't be worked out."""
        try:
            v = self._work(self.tree, look or (lambda name: {}[name]))
        except RecursionError as e:
            raise FormulaError("the formula is too long") from e
        except (ValueError, OverflowError, ZeroDivisionError) as e:
            if isinstance(e, FormulaError):
                raise
            raise FormulaError("it can't be worked out with these values") from e
        if isinstance(v, (int, float)) and not math.isfinite(v):
            raise FormulaError("the answer is not a number")
        return v

    def _work(self, t, look):
        op = t[0]
        if op in ("n", "s"):
            return t[1]
        if op == "w":
            if t[1] in CONSTANTS:
                return CONSTANTS[t[1]]
            try:
                return look(t[1])
            except KeyError:
                raise FormulaError(f'there is nothing called "{t[1]}"') from None
        if op == "neg":
            return -number(self._work(t[1], look))
        if op == "if":
            return self._work(t[1][1 if number(self._work(t[1][0], look), "the question in if") else 2], look)
        if op == "call":
            return float(FUNCTIONS[t[1]][0](*(number(self._work(a, look), t[1]) for a in t[2])))
        a, b = self._work(t[1], look), self._work(t[2], look)
        if op in ("=", "==", "<>", "!="):
            same = a.strip().lower() == b.strip().lower() if isinstance(a, str) and isinstance(b, str) \
                else not isinstance(a, str) and not isinstance(b, str) and abs(a - b) <= 1e-9 * max(1, abs(a), abs(b))
            return float(same == (op in ("=", "==")))
        if op == "&":
            return "".join(x if isinstance(x, str) else f"{x:.6g}" for x in (a, b))[:500]
        a, b = number(a), number(b)
        if op in "<>" or op in ("<=", ">="):
            return float({"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op])
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "^":
            v = a ** b
            return number(v) if not isinstance(v, complex) else math.nan
        if b == 0:
            raise FormulaError("it divides by 0")
        return a / b if op == "/" else _mod(a, b)


def is_name(text) -> bool:
    """Can *text* be the name of a value in formulas?"""
    s = str(text or "").lower()
    return bool(re.fullmatch(r"[a-z_]\w{0,39}", s, re.ASCII)) and s not in FUNCTIONS and s not in CONSTANTS \
        and s not in UNITS and s not in ("if", "copy", "copies")
