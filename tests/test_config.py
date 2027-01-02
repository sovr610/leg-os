"""Configuration: strict loading, validation rules, and the reference YAML (blueprint §11)."""

from pathlib import Path

import pytest

from m63_omni.config import ConfigError, blueprint, load_config, reference, tiny

ROOT = Path(__file__).resolve().parent.parent


def test_full_yaml_is_the_reference_config():
    assert load_config(ROOT / "configs" / "full.yaml") == reference()
    assert load_config(ROOT / "configs" / "tiny.yaml") == tiny()


def test_reference_shape_matches_blueprint():
    c = reference()
    assert c.layer_kinds() == ["gdn", "gdn", "gdn", "gated_gqa"] * 12
    assert c.memory_anchor_indices() == [15, 31, 47]
    # decision 24: DeepSeek-V4.1-style MoE at the blueprint's budget (the blueprint's own is blueprint())
    assert (c.moe.routed_experts, c.moe.shared_experts, c.moe.top_k, c.moe.expert_hidden) == (160, 1, 6, 640)
    assert (c.moe.router, c.moe.routed_scaling_factor, c.moe.balance_loss, c.moe.ffn_clamp) == (
        "normalized_sqrt_softplus_with_load_bias", 1.5, "sequence", 10.0)
    assert c.moe.modality_bias and c.moe.max_nodes_per_token * c.moe.experts_per_node == c.moe.routed_experts
    b = blueprint().moe
    assert (b.routed_experts, b.shared_experts, b.top_k, b.expert_hidden, b.router) == (
        64, 1, 2, 1536, "normalized_sigmoid_with_load_bias")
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


@pytest.mark.parametrize("training, message", [
    ({"peak_lr": -1e-3}, "peak_lr must be a positive"),
    ({"peak_lr": 0.0}, "peak_lr must be a positive"),
    ({"min_lr_ratio": -1.0}, "min_lr_ratio must be in"),
    ({"min_lr_ratio": 3.0}, "min_lr_ratio must be in"),
    ({"betas": [0.9]}, "betas must be two numbers"),
    ({"betas": [0.9, 1.0]}, "betas must be two numbers"),
    ({"betas": [0.9, "x"]}, "betas must be two numbers"),
    ({"eps": -1.0}, "eps must be > 0"),
    ({"weight_decay": -0.1}, "weight_decay must be >= 0"),
    ({"seq_len": 0}, "seq_len must be >= 1"),
    ({"clip_grad_norm": -1.0}, "clip_grad_norm must be > 0"),
    ({"clip_grad_norm": 0.0}, "clip_grad_norm must be > 0"),  # clip_grad_norm_(max_norm=0) zeroes every gradient
    ({"lambda_mtp": -5.0}, "loss weights must be finite and >= 0: lambda_mtp"),
    ({"warmup_positions": -1}, "warmup_positions and batch_ramp_positions must be >= 0"),
    ({"global_batch_tokens": 0}, "global_batch_tokens and batch_ramp_start_tokens must be >= 1"),
])
def test_training_hyperparameters_are_validated(training, message):
    with pytest.raises(ConfigError, match=message):
        tiny(training=training)


def test_training_edge_values_that_stay_valid():
    t = tiny(training={"warmup_positions": 0, "min_lr_ratio": 1.0, "clip_grad_norm": float("inf"), "lambda_mtp": 0.0,
                       "betas": [0.0, 0.999], "batch_ramp_positions": 0}).training
    assert t.warmup_positions == 0 and t.clip_grad_norm == float("inf") and t.betas == (0.0, 0.999)


@pytest.mark.parametrize("section, key", [("moe", "top_k"), ("training", "warmup_positions"), ("model", "layers")])
def test_bools_are_not_integers(section, key):
    with pytest.raises(ConfigError, match=f"{section}.{key}: expected int"):
        reference().replace(**{section: {key: True}})


@pytest.mark.parametrize("override, message", [
    ({"moe": {"experts_per_node": 0}}, "experts_per_node must be >= 1"),
    ({"attention": {"kv_heads": 0}}, "kv_heads must be >= 1"),
    ({"model": {"hybrid_pattern": []}}, "hybrid_pattern must not be empty"),
    ({"gdn": {"heads": 0, "value_heads": 4}}, "gdn.heads must be >= 1"),
    ({"multimodal": {"hop_ms": 0.0}}, "hop_ms must be > 0"),
    ({"multimodal": {"audio_downsample": 0}}, "audio_downsample >= 1"),
    ({"multimodal": {"av_chunk_ms": 2000, "audio_chunk_tokens": 0}}, "audio_chunk_tokens >= 1"),
])
def test_zero_divisors_are_config_errors(override, message):
    with pytest.raises(ConfigError, match=message):  # not ZeroDivisionError
        reference().replace(**override)


def test_an_extends_cycle_is_a_config_error(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    (tmp_path / "self.yaml").write_text("extends: self.yaml\n")
    for name in ("a.yaml", "self.yaml"):
        with pytest.raises(ConfigError, match="extends cycle"):
            load_config(tmp_path / name)
    (tmp_path / "c.yaml").write_text("extends: d.yaml\nmoe: {top_k: 1}\n")  # a plain chain still loads
    (tmp_path / "d.yaml").write_text("training: {seed: 7}\n")
    assert load_config(tmp_path / "c.yaml").training.seed == 7
