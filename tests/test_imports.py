import pytest


def test_imports():
    import jepa_rbd  # noqa: F401
    pytest.importorskip("rodeo")
    import rodeo.io.export  # noqa: F401
    import rodeo.metrics  # noqa: F401
