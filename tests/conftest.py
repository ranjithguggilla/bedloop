import pytest

from bedloop import data, features, pipeline


@pytest.fixture(scope="session")
def frame():
    return data.load_clean().sample(6000, random_state=3).reset_index(drop=True)


@pytest.fixture(scope="session")
def feats(frame):
    return features.build_features(frame)


@pytest.fixture(scope="session")
def study(tmp_path_factory):
    out = tmp_path_factory.mktemp("study")
    result = pipeline.run(out, sample=8000, n_boot=8)
    return out, result
