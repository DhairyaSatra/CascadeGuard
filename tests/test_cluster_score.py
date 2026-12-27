from cascadeguard.cluster import cluster, majority_answer
from cascadeguard.score import features


def test_cluster_and_features():
    s = ["Paris", "paris.", "The Paris", "Lyon", "Nice"]
    cl = cluster(s, "triviaqa")
    assert cl[0] == [0, 1, 2] and majority_answer(s, cl) == "Paris"
    top, ent, k = features(cl, 5)
    assert top == 0.6 and k == 3 and ent > 0
    assert cluster(["1,280", "1280.0", "7"], "gsm8k")[0] == [0, 1]


def test_logprob_features_optional():
    s = ["Paris", "paris.", "The Paris", "Lyon", "Nice"]
    cl = cluster(s, "triviaqa")
    base = features(cl, 5, "Capital of France?", s)
    f = features(cl, 5, "Capital of France?", s, [-0.1, -0.2, -0.3, -2.0, -1.0])
    assert len(base) == 8 and f[:8] == base
    assert abs(f[8] - (-0.2)) < 1e-9 and abs(f[9] - (-0.72)) < 1e-9 and f[10] == -2.0   # majority mean, all mean, min


def test_semantic_cluster_merges_with_cached_decisions():
    from cascadeguard.nli import _key, semantic_cluster

    class FakeCache:                                   # no model download in tests
        d = {_key("q", "Feet", "Foot"): True, _key("q", "Feet", "Hand"): False, _key("q", "Foot", "Hand"): False}
        same = lambda self, q, a, b: self.d[_key(q, a, b)]

    s = ["Feet", "Foot", "Feet", "Hand", "Foot"]
    cl = semantic_cluster("q", s, "triviaqa", FakeCache())
    assert sorted(map(sorted, cl)) == [[0, 1, 2, 4], [3]] and s[cl[0][0]] == "Feet"
    assert semantic_cluster("q", ["7", "8"], "gsm8k", None) == [[0], [1]]       # GSM8K keeps exact


def test_cascade_routes_and_answers():
    from cascadeguard.cascade import answer
    ask_s, ask_l = lambda q: ["Paris"] * 5, lambda q: "LARGE"
    assert answer("q", ask_s, ask_l, lambda q, s, c: 0.9, 0.5) == dict(tier="small", score=0.9, answer="Paris")
    assert answer("q", ask_s, ask_l, lambda q, s, c: 0.1, 0.5)["answer"] == "LARGE"


def test_multiple_choice_label_and_cluster():
    from cascadeguard.cluster import cluster
    from cascadeguard.label import correct
    assert correct("B", ["B"], "mmlu") and correct("b", ["B"], "medqa") and not correct("The answer is C", ["B"], "mmlu")
    assert cluster(["A", "a.", "B", "A", "C"], "medqa")[0] == [0, 1, 3]
