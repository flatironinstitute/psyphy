import importlib
import subprocess
import sys
import warnings

# families whose __all__ is public; "published" is a dataset module, not a name
FAMILIES = [
    "psyphy.model",
    "psyphy.model.likelihood",
    "psyphy.inference",
    "psyphy.posterior",
    "psyphy.data",
    "psyphy.viz",
    "psyphy.trial_placement",
    "psyphy.utils",
]

# the 12 names 0.0.6 listed in psyphy.__all__
TOP_006 = [
    "WPPM", "Prior", "OddityTask", "OddityTaskConfig", "GaussianNoise", "StudentTNoise",
    "MAPOptimizer", "LangevinSampler", "LaplaceApproximation",
    "ResponseData", "TrialBatch", "TrialData",
]  # fmt: skip


def _family_names():
    """name -> {family: object}, over every family's __all__"""
    out = {}
    for fam in FAMILIES:
        mod = importlib.import_module(fam)
        for name in mod.__all__:
            if name != "published":
                out.setdefault(name, {})[fam] = getattr(mod, name)
    return out


def test_every_family_name_is_at_top_level():
    import psyphy as psy

    names = _family_names()
    assert len(names) == 44
    for name, homes in names.items():
        assert name in psy.__all__, name
        for obj in homes.values():
            assert getattr(psy, name) is obj, name


def test_no_two_families_export_one_name_for_two_objects():
    names = _family_names()
    collisions = {
        n: sorted(h) for n, h in names.items() if len({id(o) for o in h.values()}) > 1
    }
    assert not collisions


def test_names_promised_in_006_stay():
    import psyphy as psy

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in TOP_006:
            assert name in psy.__all__, name
            getattr(psy, name)


def test_viz_reachable_in_fresh_session():
    code = "import psyphy as psy; psy.viz; psy.NUTSSampler"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
