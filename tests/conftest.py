import pytest

from triage.generate import generate
from triage.model import Triager, train


@pytest.fixture(scope="session")
def tickets():
    return generate(rows=600, seed=7)


@pytest.fixture(scope="session")
def trained(tickets):
    """(Triager, metrics) trained once and shared by every test."""
    pipeline, metrics = train(tickets)
    return Triager(pipeline), metrics


@pytest.fixture(scope="session")
def triager(trained):
    return trained[0]
