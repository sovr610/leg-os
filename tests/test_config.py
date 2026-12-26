"""Configuration: strict loading, validation rules, and the reference YAML (blueprint §11)."""

from pathlib import Path

import pytest

from m63_omni.config import ConfigError, load_config, reference, tiny

ROOT = Path(__file__).resolve().parent.parent


def test_full_yaml_is_the_reference_config():
    assert load_config(ROOT / "configs" / "full.yaml") == reference()
    assert load_config(ROOT / "configs" / "tiny.yaml") == tiny()


def test_reference_shape_matches_blueprint():
    c = reference()
    assert c.layer_kinds() == ["gdn", "gdn", "gdn", "gated_gqa"] * 12
    assert c.memory_anchor_indices() == [15, 31, 47]
    assert (c.moe.routed_experts, c.moe.shared_experts, c.moe.top_k, c.moe.expert_hidden) == (64, 1, 2, 1536)
    assert (c.attention.query_heads, c.attention.kv_heads, c.attention.head_dim, c.attention.rotary_dims) == (32, 8, 128, 32)


def test_fingerprint_is_stable_and_sensitive():
    assert reference().fingerprint() == reference().fingerprint()
    assert reference().replace(moe={"top_k": 4}).fingerprint() != reference().fingerprint()


@pytest.mark.parametrize(
    "override, message",
    [
        ({"moe": {"topk": 2}}, "unknown key"),
        ({"moe": {"token_dropping": True}}, "token dropping is forbidden"),
        ({"memory": {"anchors": [15]}}, "not an attention layer"),
        ({"memory": {"untrusted_persistent_writes": True}}, "untrusted_persistent_writes"),
        ({"gdn": {"inner_width": 1024}}, "inner_width"),
        ({"multimodal": {"audio_tokens_per_second": 12.5}}, "audio_tokens_per_second"),
        ({"model": {"layers": 46}}, "multiple of the hybrid pattern"),
        ({"gdn": {"decay_gate_dtype": "bfloat16"}}, "float32"),
        ({"moe": {"top_k": "2"}}, "expected int"),
    ],
)
def test_invalid_configs_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        reference().replace(**override)


def test_every_shipped_config_validates():
    paths = sorted((ROOT / "configs").rglob("*.yaml"))
    assert len(paths) >= 10
    for p in paths:
        load_config(p)


def test_the_loader_validates_tournament_directives(tmp_path):
    """``tournament:`` directives are ignored by the loader but not unchecked: a typo cannot pass validate-configs."""
    p = tmp_path / "v.yaml"
    for body, message in (("tournament: {match_actve: kda}\n", "tournament directives must be a mapping"),
                          ("tournament: 5\n", "tournament directives must be a mapping"),
                          ("tournament: {match_active: ''}\n", "tournament.match_active must name a sibling")):
        p.write_text(body)
        with pytest.raises(ConfigError, match=message):
            load_config(p)
    p.write_text("tournament: {match_active: kda}\n")  # the loader does not resolve the reference: the runner does
    assert load_config(p) == reference()


def test_validate_configs_checks_match_active_references(tmp_path, capsys):
    from m63_omni.cli import main

    files = {"kda.yaml": "training: {seed: 1}\n", "good.yaml": "tournament: {match_active: kda}\n",
             "missing.yaml": "tournament: {match_active: no_such_variant}\n",
             "chained.yaml": "tournament: {match_active: good}\n", "typo.yaml": "tournament: {match_actve: kda}\n"}
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    assert main(["validate-configs", "--dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    status = {Path(line.split()[1].rstrip(":")).name: line.split()[0] for line in out.splitlines()}
    assert status == {"kda.yaml": "ok", "good.yaml": "ok", "missing.yaml": "FAIL", "chained.yaml": "FAIL", "typo.yaml": "FAIL"}
    assert "no_such_variant.yaml does not exist" in out and "'good' must not itself use match_active" in out
    assert main(["validate-configs", "--dir", str(ROOT / "configs")]) == 0  # the shipped iso-active arms


def test_extends_applies_parent_first():
    c = load_config(ROOT / "configs" / "tournament" / "ratio_7to1.yaml")
    assert c.model.hidden_size == 1024  # from proxy_1b3
    assert c.model.hybrid_pattern.count("gdn") == 7
    assert c.memory.anchors == (8, 16)
