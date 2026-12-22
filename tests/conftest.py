import pytest

from startup_outcomes import synthetic
from startup_outcomes.ingest import load


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    return synthetic.write(tmp_path_factory.mktemp("synth"), n_companies=600, seed=11)


@pytest.fixture(scope="session")
def tables(synth_dir):
    return load(synth_dir)
