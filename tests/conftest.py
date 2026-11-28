import pytest


@pytest.fixture(scope="session")
def spark():
    from lakehouse.io import get_spark
    s = get_spark("1g")
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()
