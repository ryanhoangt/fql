"""Restore a trained FQL agent + its state dataset, WITHOUT building the simulator.

A saved FQL run directory contains ``params_<epoch>.pkl`` (weights) and ``flags.json`` (the
env name + resolved agent config). Restoring the network skeleton needs example obs/action
shapes; the instrument also needs a set of *states* to evaluate at. Both come from the
OGBench dataset.

Importantly, we load the dataset ``.npz`` **directly** (it is plain numpy) and never call
``ogbench.make_env_and_datasets`` / ``gymnasium.make``. That avoids instantiating the MuJoCo
simulator, which (a) the instrument never needs — it only reads state vectors — and (b) may
be unavailable on a CPU box without a compiled ``mujoco_py``. Datasets are fetched from the
public OGBench mirror and cached under ``~/.ogbench/data``.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np

from agents.fql import FQLAgent
from utils.flax_utils import restore_agent

DATASET_URL = "https://rail.eecs.berkeley.edu/datasets/ogbench"
DEFAULT_DATASET_DIR = "~/.ogbench/data"


def load_flags(run_dir) -> dict:
    """Read ``flags.json`` from a run directory."""
    with open(Path(run_dir) / "flags.json") as f:
        return json.load(f)


def dataset_name_from_env(env_name: str) -> str:
    """Map an OGBench env name to its dataset file stem.

    Mirrors ``ogbench.utils.make_env_and_datasets``: for a ``...-singletask[-taskN]-v0`` env
    the dataset drops the ``singletask``/``taskN`` words, e.g.
    ``antmaze-large-navigate-singletask-v0 -> antmaze-large-navigate-v0``.
    """
    splits = env_name.split("-")
    if "singletask" in splits:
        pos = splits.index("singletask")
        return "-".join(splits[:pos] + splits[-1:])
    # Goal-conditioned / other: drop the dataset-type token before the version.
    return "-".join(splits[:-2] + splits[-1:])


def _download_if_missing(dataset_name: str, dataset_dir: str) -> Path:
    """Download ``<dataset_name>.npz`` from the OGBench mirror if not already cached."""
    ddir = Path(os.path.expanduser(dataset_dir))
    ddir.mkdir(parents=True, exist_ok=True)
    path = ddir / f"{dataset_name}.npz"
    if not path.exists():
        url = f"{DATASET_URL}/{dataset_name}.npz"
        print(f"[loading] downloading {url} -> {path} ...")
        urllib.request.urlretrieve(url, path)
    return path


def load_states(env_name: str, dataset_dir: str = DEFAULT_DATASET_DIR) -> dict:
    """Load the (env-free) OGBench dataset for ``env_name`` as a dict of numpy arrays.

    Returns at least ``observations`` and ``actions`` (float32). No reward relabeling is done
    — the instrument does not need rewards, only states and the action shape.
    """
    name = dataset_name_from_env(env_name)
    path = _download_if_missing(name, dataset_dir)
    file = np.load(path)
    return {
        "observations": file["observations"][...].astype(np.float32, copy=False),
        "actions": file["actions"][...].astype(np.float32, copy=False),
    }


def restore_fql_agent(run_dir, epoch, seed: int = 0, dataset_dir: str = DEFAULT_DATASET_DIR):
    """Rebuild and restore an FQL agent from ``run_dir`` at the given epoch (no simulator).

    Returns
    -------
    agent      : the restored :class:`FQLAgent`.
    dataset    : dict with ``observations`` / ``actions`` numpy arrays (states to instrument).
    env_name   : the OGBench env name (used to pick a default projection).
    """
    flags = load_flags(run_dir)
    env_name = flags["env_name"]
    config = flags["agent"]  # nested dict from ConfigDict.to_dict(); has all hyperparams

    dataset = load_states(env_name, dataset_dir)

    # Example batch for shape inference (FQLAgent.create needs ex obs/actions).
    ex_obs = dataset["observations"][:1]
    ex_act = dataset["actions"][:1]
    agent = FQLAgent.create(seed, ex_obs, ex_act, config)
    agent = restore_agent(agent, str(run_dir), epoch)
    return agent, dataset, env_name


def sample_states(dataset, n: int, seed: int = 0) -> np.ndarray:
    """Sample ``n`` observations from the dataset (uniformly, without replacement)."""
    obs = np.asarray(dataset["observations"])
    n = min(n, obs.shape[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(obs.shape[0], size=n, replace=False)
    return obs[idx]
