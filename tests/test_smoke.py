import cascadeguard
from cascadeguard.cascade import route


def test_package_imports():
    assert cascadeguard.__version__


def test_route():
    assert route(0.9, 0.5) == "small"
    assert route(0.1, 0.5) == "large"
