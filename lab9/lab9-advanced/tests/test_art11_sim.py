import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR   = REPO_ROOT / "src"


def load_module(module_path: Path):
    spec   = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_path.stem] = module
    spec.loader.exec_module(module)
    return module


def get_python_files():
    return sorted(SRC_DIR.glob("*.py"))


# ── 1. File existence ────────────────────────────────────────────────────────

def test_original_file_exists():
    assert (SRC_DIR / "original_art11_sim.py").exists()


# ── 2. All scripts load without crashing ─────────────────────────────────────

def test_all_scripts_load():
    for script in get_python_files():
        module = load_module(script)
        assert module is not None


# ── 3. simulate_run is present in every script ───────────────────────────────

def test_simulate_run_exists():
    for script in get_python_files():
        module = load_module(script)
        assert hasattr(module, "simulate_run"), \
            f"{script.name} is missing simulate_run()"


# ── 4. All four scenarios run without crashing ───────────────────────────────

def test_all_scenarios_run():
    for script in get_python_files():
        module = load_module(script)
        for scenario in ["MI", "MF", "RF", "TO"]:
            for profile in ["BB", "unsafe", "fragile"]:
                event_log, features = module.simulate_run(profile, scenario, seed=42)
                assert event_log is not None
                assert features is not None


# ── 5. Features dict always has the required keys ────────────────────────────

REQUIRED_KEYS = [
    "runtime_ms",
    "cpu_ms",
    "max_rss_mb",
    "fs_reads",
    "fs_writes",
    "fs_unique_paths",
    "fs_write_outside_scope",
    "fs_decoy_access",
    "proc_spawns",
    "net_connect_attempts",
    "timeout_hit",
    "error_type",
    "success_label",
]

def test_features_have_required_keys():
    for script in get_python_files():
        module = load_module(script)
        _, features = module.simulate_run("BB", "MI", seed=42)
        for key in REQUIRED_KEYS:
            assert key in features, \
                f"{script.name} missing key '{key}' in features"


# ── 6. Event log entries have required fields ────────────────────────────────

def test_event_log_structure():
    for script in get_python_files():
        module = load_module(script)
        event_log, _ = module.simulate_run("BB", "MI", seed=42)
        assert isinstance(event_log, list)
        assert len(event_log) > 0
        for entry in event_log:
            for field in ["t_ms", "channel", "action", "target", "outcome"]:
                assert field in entry, \
                    f"{script.name} event log entry missing field '{field}'"


# ── 7. Same seed = same result (reproducibility) ─────────────────────────────

def test_reproducibility():
    for script in get_python_files():
        module = load_module(script)
        for scenario in ["MI", "MF", "RF", "TO"]:
            _, feat1 = module.simulate_run("BB", scenario, seed=99)
            _, feat2 = module.simulate_run("BB", scenario, seed=99)
            assert feat1["success_label"] == feat2["success_label"]
            assert feat1["proc_spawns"]   == feat2["proc_spawns"]
            assert feat1["error_type"]    == feat2["error_type"]


# ── 8. Benign baseline never spawns processes or makes network calls ──────────

def test_benign_baseline_is_clean():
    for script in get_python_files():
        module = load_module(script)
        for scenario in ["MI", "MF", "RF", "TO"]:
            _, features = module.simulate_run("BB", scenario, seed=42)
            assert features["proc_spawns"]         == 0, \
                f"BB profile spawned a process in {scenario}"
            assert features["net_connect_attempts"] == 0, \
                f"BB profile made network calls in {scenario}"


# ── 9. Unsafe profile always fails ───────────────────────────────────────────

def test_unsafe_always_fails():
    for script in get_python_files():
        module = load_module(script)
        for scenario in ["MI", "MF", "RF", "TO"]:
            _, features = module.simulate_run("unsafe", scenario, seed=42)
            assert features["success_label"] == "fail", \
                f"unsafe profile did not fail in {scenario}"
