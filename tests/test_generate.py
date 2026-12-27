from types import SimpleNamespace as NS

from cascadeguard.data import Query, _split
from cascadeguard.generate import run


class FakeClient:  # ignores n>1 like some providers, so this also covers the top-up loop
    calls = 0
    def __init__(self):
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        FakeClient.calls += 1
        return NS(choices=[NS(message=NS(content=" Paris "), logprobs=NS(content=[NS(logprob=-1.0), NS(logprob=-3.0)]))])


def test_run_caches_and_resumes(tmp_path):
    qs = [Query(f"q{i}", "triviaqa", "Capital of France?", ["Paris"], _split(f"q{i}")) for i in range(3)]
    cfg = {"name": "m", "n_samples": 5, "temperature": 0.7}
    p = tmp_path / "c.jsonl"
    assert run(FakeClient(), cfg, qs, p, workers=2) == 3
    assert len(p.read_text().splitlines()) == 3 and FakeClient.calls == 15
    assert run(FakeClient(), cfg, qs, p) == 0          # resume: nothing new
    assert '"samples": ["Paris"' in p.read_text() and '-2.0' in p.read_text()


def test_split_is_stable():
    assert _split("triviaqa-7") == _split("triviaqa-7") in {"train", "calib", "test"}
