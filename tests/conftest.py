import pytest

from asof.demo import DEMO_TASK, demo_baseline, demo_items


@pytest.fixture(scope="session")
def items():
    return demo_items(300, seed=3)


@pytest.fixture(scope="session")
def task():
    return DEMO_TASK


@pytest.fixture(scope="session")
def baseline(items):
    return demo_baseline(items)
