"""The parser is the part most likely to meet a file it did not expect."""
import h5py
import numpy as np
import pytest

from vla.data.libero_hdf5 import (
    LiberoParseError,
    _demo_sort_key,
    instruction_from_filename,
    load_directory,
    load_hdf5,
    summarise_file,
    write_hdf5,
)


def test_round_trip_preserves_episodes(hdf5_file, episodes):
    parsed = load_hdf5(hdf5_file)
    assert len(parsed) == len(episodes)
    for a, b in zip(parsed, episodes, strict=True):
        assert len(a) == len(b)
        assert np.allclose(a.actions, b.actions)
        assert np.array_equal(a.images, b.images)
        assert a.instruction == b.instruction


def test_variable_lengths_survive(hdf5_file):
    lengths = {len(ep) for ep in load_hdf5(hdf5_file)}
    assert len(lengths) > 1, "the fixture should contain episodes of differing length"


def test_demo_ordering_is_numeric():
    names = ["demo_0", "demo_10", "demo_2"]
    assert sorted(names, key=_demo_sort_key) == ["demo_0", "demo_2", "demo_10"]


def test_instruction_from_filename():
    assert (
        instruction_from_filename("KITCHEN_SCENE1_put_the_bowl_on_the_plate_demo.hdf5")
        == "put the bowl on the plate"
    )


def test_instruction_falls_back_to_filename(tmp_path, episodes):
    path = write_hdf5(tmp_path / "LIVING_SCENE3_open_the_drawer_demo.hdf5", episodes)
    with h5py.File(path, "a") as fh:
        del fh["data"].attrs["problem_info"]
        for name in fh["data"]:
            del fh["data"][name].attrs["language_instruction"]
    assert load_hdf5(path)[0].instruction == "open the drawer"


def test_extra_observation_frame_is_trimmed(tmp_path, episodes):
    """Some exporters store T+1 observations for T actions."""
    path = write_hdf5(tmp_path / "x_demo.hdf5", episodes[:1])
    with h5py.File(path, "a") as fh:
        obs = fh["data"]["demo_0"]["obs"]
        frames = np.asarray(obs["agentview_rgb"])
        del obs["agentview_rgb"]
        obs.create_dataset(
            "agentview_rgb", data=np.concatenate([frames, frames[-1:]], axis=0)
        )
    ep = load_hdf5(path)[0]
    assert ep.images.shape[0] == ep.actions.shape[0]


def test_resize(tmp_path, episodes):
    path = write_hdf5(tmp_path / "y_demo.hdf5", episodes[:1])
    ep = load_hdf5(path, image_size=16)[0]
    assert ep.images.shape[1:3] == (16, 16)
    assert ep.images.dtype == np.uint8


def test_missing_camera_is_an_error(tmp_path, episodes):
    path = write_hdf5(tmp_path / "z_demo.hdf5", episodes[:1])
    with h5py.File(path, "a") as fh:
        del fh["data"]["demo_0"]["obs"]["agentview_rgb"]
    with pytest.raises(LiberoParseError, match="camera"):
        load_hdf5(path)


def test_missing_actions_is_an_error(tmp_path, episodes):
    path = write_hdf5(tmp_path / "w_demo.hdf5", episodes[:1])
    with h5py.File(path, "a") as fh:
        del fh["data"]["demo_0"]["actions"]
    with pytest.raises(LiberoParseError, match="actions"):
        load_hdf5(path)


def test_not_a_libero_file(tmp_path):
    path = tmp_path / "empty.hdf5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("something", data=np.zeros(3))
    with pytest.raises(LiberoParseError, match="'data' group"):
        load_hdf5(path)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_hdf5("nope.hdf5")


def test_write_rejects_empty(tmp_path):
    with pytest.raises(ValueError, match="empty dataset"):
        write_hdf5(tmp_path / "e.hdf5", [])


def test_load_directory_and_summary(tmp_path, episodes):
    write_hdf5(tmp_path / "a_demo.hdf5", episodes[:3])
    write_hdf5(tmp_path / "b_demo.hdf5", episodes[3:])
    assert len(load_directory(tmp_path)) == len(episodes)
    info = summarise_file(tmp_path / "a_demo.hdf5")
    assert info["n_demos"] == 3 and "agentview_rgb" in info["obs_keys"]


def test_load_directory_without_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "missing")
