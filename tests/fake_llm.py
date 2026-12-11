"""A stand-in chat model for tests: no network, no GPU.

Replies are given in call order. A string is a text answer (llm.invoke); a pydantic object is
a structured answer (llm.with_structured_output(schema).invoke), as the fact check and the
comedy review ask for. The last reply repeats once they run out.
"""

from types import SimpleNamespace

from core.comedy_review import PunchUpAnswer, Rewrite
from core.fact_check import FactCheckVerdict, FactFinding

NO_FINDINGS = FactCheckVerdict()


def findings(*notes) -> FactCheckVerdict:
    """A fact-check verdict from ("LINE", 2, "what is wrong", "the correct version") tuples."""
    return FactCheckVerdict(findings=[FactFinding(place=p, number=n, wrong=w, correct=c) for p, n, w, c in notes])


def punch_ups(*rewrites) -> PunchUpAnswer:
    """A comedy review from (line number, why it is weak, replacement) tuples."""
    return PunchUpAnswer(rewrites=[Rewrite(line=n, why_weak=w, replacement=r) for n, w, r in rewrites])


class ScriptedLLM:

    def __init__(self, *replies, error=None):
        self.replies, self.error, self.calls = list(replies), error, 0

    def invoke(self, messages):
        reply = self._next()
        assert isinstance(reply, str), f"call {self.calls} wanted text, the test scripted {type(reply).__name__}"
        return SimpleNamespace(content=reply)

    def with_structured_output(self, schema, method=None):
        llm = self

        class Structured:
            def invoke(self, messages):
                reply = llm._next()
                assert isinstance(reply, schema), f"call {llm.calls} wanted a {schema.__name__}, got {reply!r}"
                return reply
        return Structured()

    def _next(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.replies[min(self.calls, len(self.replies)) - 1]
