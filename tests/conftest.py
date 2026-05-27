"""Shared test fixtures.

Stage scripts use digit-prefixed filenames (01_calibrate_scene.py, ...) which
are not valid Python module names, so we load them via importlib and expose
each one through a fixture.
"""

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def stage1():
    return _load_script("01_calibrate_scene.py", "stage1")


@pytest.fixture(scope="session")
def stage3():
    return _load_script("03_build_tracks.py", "stage3")


@pytest.fixture(scope="session")
def stage4():
    return _load_script("04_extract_features.py", "stage4")


@pytest.fixture(scope="session")
def stage5():
    return _load_script("05_label_behaviors.py", "stage5")
