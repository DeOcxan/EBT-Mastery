"""tools/pilot.py formats pilot.json into pilot.md and never reaches the sealed runs."""

import json

import pytest

from equipoise.experiments.records_pilot import PilotReport
from equipoise.experiments.records_v11 import write_record
from tools import pilot

REPORT = PilotReport(
    runs=4, seeds=[900, 901], families=["autoregressive", "ebt"],
    metrics={"validation_bpc": {"pooled_sd": 0.0123, "runs": 4}},
    late_curve_noise={"with_cooldown": [{"window": 0.5, "pooled_sd": 0.02, "runs": 4}],
                      "without_cooldown": [{"window": 0.5, "pooled_sd": 0.03, "runs": 4}]},
    entropy_curve=[{"temperature": 1.0, "entropy": {"mean": 4.1, "pooled_sd": 0.1, "runs": 4}}],
    parameters={"ratio": 1.01, "ebt_parameters": 1000, "autoregressive_parameters": 990},
    archive_sha256="a" * 64, archive_bytes=10_240, script_sha256="b" * 64,
    training_fingerprint="e" * 64,
    candidates={"autoregressive": {"learning_rate": 0.001}, "ebt": {"learning_rate": 0.002}},
    runtime={"torch": "2.15.0", "device": "cpu", "device_settings": {"type": "cpu"}},
    code_fingerprint="c" * 64, data_sha256="d" * 64, protocol={"beta2": 0.999},
    protocol_sha256={"training": None, "evaluation": None},
)  # fmt: skip


def test_pilot_md_holds_every_pooled_output_and_regenerates_byte_for_byte(tmp_path):
    write_record(tmp_path / "pilot.json", REPORT)
    path = pilot.format_pilot(tmp_path)
    text = path.read_text()
    assert "| validation BPC | 0.0123 | 4 |" in text
    assert "| with_cooldown | 0.500 | 0.0200 | 4 |" in text
    assert "| 1.000 | 4.1000 | 0.1000 |" in text
    assert f"archive SHA-256: {'a' * 64} (10 240 bytes)" in text
    first = path.read_bytes()
    assert pilot.format_pilot(tmp_path).read_bytes() == first


def test_pilot_md_refuses_a_missing_or_extra_field(tmp_path):
    write_record(tmp_path / "pilot.json", REPORT)
    payload = json.loads((tmp_path / "pilot.json").read_text())
    for changed in ({**payload, "per_family": {}}, {k: v for k, v in payload.items()
                                                    if k != "metrics"}):  # fmt: skip
        (tmp_path / "pilot.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="fields differ"):
            pilot.format_pilot(tmp_path)
    assert not (tmp_path / "pilot.md").exists()


def test_pilot_md_refuses_a_directory_with_an_archive_or_inside_the_sealed_runs(tmp_path):
    write_record(tmp_path / "pilot.json", REPORT)
    (tmp_path / "sealed.tar").write_bytes(b"x")
    with pytest.raises(ValueError, match="holds an archive"):
        pilot.format_pilot(tmp_path)
    sealed = tmp_path / "sealed"
    (sealed / "runs" / "ebt-seed900").mkdir(parents=True)
    (sealed / "runs" / "ebt-seed900" / "pilot_run.json").write_text("{}")
    inside = sealed / "out"
    inside.mkdir()
    write_record(inside / "pilot.json", REPORT)
    with pytest.raises(ValueError, match="inside the pilot's sealed working directory"):
        pilot.format_pilot(inside)
    assert not (inside / "pilot.md").exists() and not (tmp_path / "pilot.md").exists()
