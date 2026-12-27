from cascadeguard.label import correct, norm


def test_norm_folds_unicode_punctuation_articles():
    assert norm("Ross Bagdasarian.") == norm("ross bagdasarian")
    assert norm("The Café") == "cafe"
    assert norm("Campbell‑Bannerman") == norm("Campbell-Bannerman")


def test_correct():
    assert correct("Exile.", ["exile", "Exiled"], "triviaqa")
    assert not correct("Slade", ["David Seville"], "triviaqa")
    assert correct("The answer is 1,280.", ["1280"], "gsm8k")
    assert not correct("no number", ["5"], "gsm8k")
