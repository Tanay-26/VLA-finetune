import numpy as np
import pytest

from vla.data.libero_hdf5 import write_hdf5
from vla.data.normalizer import ActionNormalizer
from vla.data.synthetic import generate_episodes
from vla.data.text import build_text_tokenizer
from vla.data.tokenizer import ActionTokenizer
from vla.envs.pickplace import all_instructions


@pytest.fixture(scope="session")
def episodes():
    """A handful of real (small) demonstrations, generated once per session."""
    return generate_episodes(n_episodes=6, seed=0, image_size=32, max_steps=40)


@pytest.fixture(scope="session")
def normalizer(episodes):
    return ActionNormalizer.fit(episodes)


@pytest.fixture(scope="session")
def text_tokenizer(tmp_path_factory):
    return build_text_tokenizer(all_instructions())


@pytest.fixture(scope="session")
def action_tokenizer(text_tokenizer):
    return ActionTokenizer(n_bins=256, vocab_size=len(text_tokenizer) + 256)


@pytest.fixture
def hdf5_file(tmp_path, episodes):
    return write_hdf5(tmp_path / "SCENE1_pick_up_the_block_demo.hdf5", episodes)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(0)
