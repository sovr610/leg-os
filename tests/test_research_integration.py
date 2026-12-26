"""Cross-group checks for the December 2026 research options (IMPLEMENTATION.md decision 21, "where groups meet").

Each group's own tests cover its option alone; these cover the places where two groups' changes meet in shared code.
"""

from pathlib import Path

import pytest
import torch

from m63_omni.config import reference, tiny
from m63_omni.eval.bpb import synthetic_progression_items
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import build_manifest
from m63_omni.model.sparse_attention import freeze_all_but_indexers, indexer_parameters
from m63_omni.runtime import capacity as cap
from m63_omni.train.encoder_schedule import encoder_lr_multipliers, encoder_of
from m63_omni.train.muon import route_parameter
from m63_omni.train.sft_readout import make_sft_readout
from m63_omni.train.tournament import Candidate, _set_explicit, build_candidates, candidate_calibration, run_tournament
from m63_omni.train.trainer import Trainer, build_optimizer, synthetic_batch

ROOT = Path(__file__).resolve().parents[1]
ENC = {"encoder_lr_mult": 0.2, "encoder_layer_decay": 0.5, "encoder_schedule_audio": "on"}
QSA = {"kind": "qsa", "budget_tokens": 8, "compress_ratio": 4, "local_window": 4, "indexer_heads": 2}


def _groups_by_param(opt):
    return {id(p): g for g in opt.param_groups for p in g["params"]}


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_both_optimizers_give_encoder_parameters_their_lr_multiplier(optimizer):
    cfg = tiny(training={"optimizer": optimizer}, multimodal=ENC)
    model = M63Omni(cfg)
    mult = encoder_lr_multipliers(model, cfg)
    assert mult  # the schedule is active
    groups = _groups_by_param(build_optimizer(model, cfg))
    for name, p in model.named_parameters():
        g = groups[id(p)]
        assert g.get("lr_mult", 1.0) == pytest.approx(mult.get(name, 1.0)), name
        if encoder_of(name) is None:
            assert "lr_mult" not in g, name
    if optimizer == "muon":  # base groups keep their order (checkpoint layout): muon, adamw, adamw_no_decay
        opt = build_optimizer(model, cfg)
        assert [g["use_muon"] for g in opt.param_groups[:3]] == [True, False, False]
        assert all("lr_mult" not in g for g in opt.param_groups[:3])
        assert all(len(g["routes"]) == len(g["params"]) for g in opt.param_groups if g["use_muon"])


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_trainer_sets_scaled_learning_rates_for_encoder_groups(optimizer):
    cfg = tiny(training={"optimizer": optimizer}, multimodal={**ENC, "encoder_freeze_positions": 10})
    torch.manual_seed(0)
    t = Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 1, 16), total_positions=10**6)
    m = t.train_step()
    assert m["encoder_phase"] == "encoders_frozen"
    for g in t.opt.param_groups:
        assert g["lr"] == pytest.approx(m["lr"] * g.get("lr_mult", 1.0))


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_cooldown_branch_while_encoders_are_frozen(optimizer):
    cfg = tiny(training={"optimizer": optimizer}, multimodal={**ENC, "encoder_freeze_positions": 10**9})
    torch.manual_seed(0)
    t = Trainer(M63Omni(cfg), lambda c: synthetic_batch(cfg, c, 1, 16), total_positions=10**6, media_start_positions=7)
    t.train_step()
    vision = t.model.multimodal.vision.layers[0].qkv.weight
    assert not vision.requires_grad  # frozen by the schedule
    branch = t.cooldown_branch(2)  # used to fail: the branch optimizer skipped frozen parameters
    assert branch.media_start_positions == 7
    assert len(branch.opt.param_groups) == len(t.opt.param_groups)
    assert not t.model.multimodal.vision.layers[0].qkv.weight.requires_grad  # the original is untouched
    before = branch.model.multimodal.vision.layers[0].qkv.weight.detach().clone()
    out = branch.train_step()
    assert out["encoder_phase"] == "encoders_frozen"
    assert torch.equal(branch.model.multimodal.vision.layers[0].qkv.weight, before)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_cooldown_branch_of_a_qsa_warmup_trainer_trains_only_the_indexers(optimizer):
    """QSA warm-up (freeze_all_but_indexers, then a Trainer) meets the cooldown branch: the branch optimizer holds the
    parameters the parent optimizer holds and no others (it used to re-enable every frozen parameter, so the parent's
    optimizer state did not load)."""
    cfg = tiny(multimodal={"enabled": False}, attention={"sparse": {**QSA, "phase": "warmup"}},
               training={"optimizer": optimizer})
    torch.manual_seed(0)
    model = M63Omni(cfg).train()
    freeze_all_but_indexers(model)
    t = Trainer(model, lambda c: synthetic_batch(cfg, c, 2, 48, 0), total_positions=10**6)
    t.train_step()
    branch = t.cooldown_branch(2)
    assert [len(g["params"]) for g in branch.opt.param_groups] == [len(g["params"]) for g in t.opt.param_groups]
    assert [p.requires_grad for p in branch.model.parameters()] == [p.requires_grad for p in t.model.parameters()]
    before = {k: v.clone() for k, v in branch.model.state_dict().items()}
    branch.train_step()
    changed = [k for k, v in branch.model.state_dict().items() if not torch.equal(v, before[k])]
    assert changed and all(".indexer." in k for k in changed)
    # any parameter frozen before the trainer was built stays out of the branch, and stays frozen there
    plain = tiny(multimodal={"enabled": False}, training={"optimizer": optimizer})
    torch.manual_seed(0)
    model = M63Omni(plain)
    model.embed.weight.requires_grad_(False)
    t = Trainer(model, lambda c: synthetic_batch(plain, c, 1, 16), total_positions=10**6)
    t.train_step()
    branch = t.cooldown_branch(2)
    embed = branch.model.embed.weight.detach().clone()
    branch.train_step()
    assert not branch.model.embed.weight.requires_grad and torch.equal(branch.model.embed.weight, embed)


def test_muon_and_adamw_never_decay_ngram_tables_or_trust_offsets():
    cfg = tiny(multimodal={"enabled": False}, ngram={"enabled": True}, model={"trust_conditioning": "additive"},
               training={"optimizer": "muon"})
    model = M63Omni(cfg)
    names = [n for n, _ in model.named_parameters() if n.startswith(("ngram.table", "trust_embed"))]
    assert len(names) == 2
    params = dict(model.named_parameters())
    for n in names:
        assert route_parameter(n, params[n], cfg).kind == "adamw_no_decay"
    for opt_cfg in (cfg, cfg.replace(training={"optimizer": "adamw"})):
        groups = _groups_by_param(build_optimizer(model, opt_cfg))
        assert all(groups[id(params[n])]["weight_decay"] == 0.0 for n in names)


def test_mhc_static_biases_and_gates_stay_on_adamw_without_decay():
    """mHC's [n, n] Sinkhorn logit bias b_res is a bias like b_pre / b_post, not a projection: no Muon, no decay
    (decay would pull the near-identity stream mix towards uniform mixing)."""
    cfg = tiny(multimodal={"enabled": False}, model={"residual": "mhc"}, training={"optimizer": "muon"})
    model = M63Omni(cfg)
    params = dict(model.named_parameters())
    names = [n for n in params if ".res_" in n and n.rsplit(".", 1)[-1] in ("b_res", "b_pre", "b_post", "alpha")]
    assert {n.rsplit(".", 1)[-1] for n in names} == {"b_res", "b_pre", "b_post", "alpha"}
    assert {n.split(".")[2] for n in names} == {"res_mixer", "res_moe"}
    for n in names:
        assert route_parameter(n, params[n], cfg).kind == "adamw_no_decay", n
    for opt_cfg in (cfg, cfg.replace(training={"optimizer": "adamw"})):
        groups = _groups_by_param(build_optimizer(model, opt_cfg))
        for n in names:
            assert groups[id(params[n])]["weight_decay"] == 0.0 and not groups[id(params[n])].get("use_muon"), n


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_sft_readout_clips_indexer_and_backbone_gradients_separately(optimizer, monkeypatch):
    """The post-SFT readout (training) uses the trainer's clipping rule for QSA indexers (mixers): a large indexer KL
    must not shrink the readout's LM update, so the LM parameters after a step do not depend on its weight."""
    items = synthetic_progression_items(tiny(), 4)
    lm = {}
    for w in (1.0, 1e6):
        cfg = tiny(multimodal={"enabled": False}, attention={"sparse": {**QSA, "indexer_loss_weight": w}},
                   training={"optimizer": optimizer, "clip_grad_norm": 1.0})
        torch.manual_seed(0)
        tuned = make_sft_readout(items, steps=1, batch_size=2, lr=1e-3)(M63Omni(cfg))
        idx = {id(p) for p in indexer_parameters(tuned)}
        lm[w] = {n: p.detach() for n, p in tuned.named_parameters() if id(p) not in idx}
    assert all(torch.equal(lm[1.0][n], lm[1e6][n]) for n in lm[1.0])
    groups = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        params = list(params)
        groups.append({id(p) for p in params})
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    torch.manual_seed(0)
    tuned = make_sft_readout(items, steps=1, batch_size=2, lr=1e-3)(M63Omni(cfg))
    idx = {id(p) for p in indexer_parameters(tuned)}
    assert groups == [{id(p) for p in tuned.parameters()} - idx, idx]  # the readout's copy, as Trainer.train_step


def test_nvfp4_weights_count_moe_layers_only_and_leave_host_tables_out():
    cfg = reference().replace(moe={"first_dense_layers": 2})
    m = build_manifest(cfg)
    q = cap.quantized_weight_bytes(cfg, m)
    n_moe = len(cfg.moe_layer_indices())
    assert n_moe == cfg.model.layers - 2
    E, d = cfg.moe.routed_experts, cfg.model.hidden_size
    assert q["routers"] == n_moe * E * d * 4
    assert q["routed_experts"] == pytest.approx(m.resident["routed_experts"] * 0.5625 + 4 * 3 * n_moe * E)
    assert q["total"] == pytest.approx(q["routed_experts"] + q["routers"] + q["other"]) and "host_dram" not in q

    host = reference().replace(ngram={"enabled": True, "offload": "host"})
    mh = build_manifest(host)
    qh = cap.quantized_weight_bytes(host, mh)
    tables = cap.host_offloaded_params(host)
    assert tables > 0 and qh["host_dram"] == tables * 2
    assert qh["total"] == pytest.approx(qh["routed_experts"] + qh["routers"] + qh["other"])
    assert qh["saving"] == pytest.approx((mh.total - tables) * 2 - qh["total"])
    # sessions: the same GPU weight bytes whether given explicitly or derived (BF16)
    bf16 = (mh.total - tables) * 2
    assert cap.sessions_per_deployment(host, mh.total, 8, 80e9, 32768) == \
        cap.sessions_per_deployment(host, mh.total, 8, 80e9, 32768, weights=bf16)


def test_indexer_bytes_follow_the_always_on_loop():
    sp = {"kind": "qsa", "budget_tokens": 8, "compress_ratio": 4, "local_window": 4, "indexer_heads": 2}
    cfg = tiny(multimodal={"enabled": False}, attention={"sparse": sp}, model={"layers": 12},
               memory={"anchors": [4, 12]}, loop={"enabled": True, "mode": "always", "first_layer": 5,
                                                   "last_layer": 8, "max_passes": 2, "default_passes": 1,
                                                   "train_pass_probabilities": [0.5, 0.5]})
    full = cap.indexer_key_bytes_per_token(cfg, loop_passes=cfg.loop.max_passes)
    optional = cfg.replace(loop={"mode": "optional"})  # defaults to one pass
    assert full > cap.indexer_key_bytes_per_token(optional) == cap.indexer_key_bytes_per_token(optional, loop_passes=1)
    assert cap.indexer_key_bytes_per_token(cfg) == full  # None = max passes for the always-on loop
    assert cap.session_footprint(cfg, 64).indexer == cap.indexer_key_bytes_per_token(cfg, 2, cfg.loop.max_passes) * 64
    assert cap.decode_kv_bytes_read(cfg, 64) == cap.decode_kv_bytes_read(cfg, 64, loop_passes=cfg.loop.max_passes)


def test_every_tournament_variant_builds_on_tiny_with_all_fit_mechanisms():
    variants = sorted((ROOT / "configs" / "tournament").glob("*.yaml"))
    cands = {c.name: c for c in build_candidates(tiny(), variants)}
    assert len(cands) == len(variants)
    assert cands["kda_gva2x_isoactive"].matched == "kda" and cands["kda"].matched is None
    assert cands["batch_16m_lr3e4"].scales["global_batch_tokens"] == pytest.approx(2.0)
    assert cands["moe_latent_a4"].extends and cands["moe_latent_a4"].base is not None
    cache: dict = {}
    for name in ("kda_gva2x_isoactive", "kda_width_half_isoactive"):
        for note in candidate_calibration(cands[name], cache):  # parameters are re-fitted per base: not compared
            assert "parameters" not in note.split("differs:")[-1]


def test_explicit_fit_replaces_a_scaled_key():
    ov = {"scale": {"moe": {"expert_hidden": 0.5, "routed_experts": 2}}, "gdn": {"heads": 2}}
    out = _set_explicit(ov, "moe", "expert_hidden", 24)
    assert out["moe"]["expert_hidden"] == 24 and out["scale"] == {"moe": {"routed_experts": 2}}
    assert "scale" not in _set_explicit({"scale": {"moe": {"expert_hidden": 0.5}}}, "moe", "expert_hidden", 8)
    assert ov["scale"]["moe"]["expert_hidden"] == 0.5  # the input is not mutated


def test_a_batch_ratio_in_a_scale_section_sets_the_rows_per_step(tmp_path):
    """A batch ratio written in a ``scale: {training: ...}`` section (backbone group's mechanism) is a batch arm like
    the same ratio written relative to the parent (training group's): both train with the same rows per step."""
    t = tiny().training
    scaled = tmp_path / "scale_batch.yaml"
    scaled.write_text("scale: {training: {global_batch_tokens: 2, peak_lr: 1.5}}\n")
    explicit = tmp_path / "rel_batch.yaml"  # no `extends`: relative to the tournament base
    explicit.write_text(f"training: {{global_batch_tokens: {2 * t.global_batch_tokens}, peak_lr: {1.5 * t.peak_lr}}}\n")
    s, e = build_candidates(tiny(), [scaled, explicit])
    assert s.cfg.fingerprint() == e.cfg.fingerprint()
    assert s.scales == pytest.approx({"global_batch_tokens": 2.0, "peak_lr": 1.5}) and e.scales == pytest.approx(s.scales)
    assert s.batch_scale == e.batch_scale == 2.0
    for first, second in ((s, e), (e, s)):  # the result no longer depends on the file order
        rep = run_tournament([first, second], steps=2, batch=1, seq_len=16, eval_batches=1, timing_repeats=1)
        (r,) = rep.results
        assert r.name == first.name and r.batch_rows == 2 and r.steps == 1
        assert r.training_effective["global_batch_tokens"] == 2 * t.global_batch_tokens
        assert "identical to " + first.name in rep.skipped[second.name]
        assert f"- {first.name}: global_batch_tokens x2" in rep.to_markdown()
    # equal configurations that train with different rows per step are different experiments
    a, b = Candidate("a", s.cfg, {}), Candidate("b", s.cfg, {}, scales={"global_batch_tokens": 2.0})
    rep = run_tournament([a, b], steps=2, batch=1, seq_len=16, eval_batches=1, timing_repeats=1)
    assert {r.name: r.batch_rows for r in rep.results} == {"a": 1, "b": 2} and not rep.skipped


def test_explicit_and_scaled_spellings_of_a_rope_arm_build_the_same_candidate(tmp_path):
    """fit_mtp_rotary (mixers) keeps the MTP draft layer's RoPE for a ``scale:`` spelling (backbone) too."""
    explicit = tmp_path / "rope_half_explicit.yaml"
    explicit.write_text("attention: {rotary_dims: 4}\n")
    scaled = tmp_path / "rope_half_scaled.yaml"
    scaled.write_text("scale: {attention: {rotary_dims: 0.5}}\n")
    base = tiny()  # 8 RoPE dims
    e, s = build_candidates(base, [explicit, scaled])
    for c in (e, s):
        assert c.cfg.attention.rotary_dims == 4, c.name
        assert c.cfg.mtp.attention_rotary_dims(c.cfg.attention) == base.mtp.attention_rotary_dims(base.attention) == 8
    assert e.cfg.fingerprint() == s.cfg.fingerprint()
    # the value-heads report reads scaled keys too
    base = tiny(gdn={"value_heads": 4, "inner_width": 64})
    vh = tmp_path / "vh_scaled.yaml"
    vh.write_text("scale: {gdn: {value_heads: 0.75}}\n")
    vx = tmp_path / "vh_explicit.yaml"
    vx.write_text("gdn: {value_heads: 3}\n")
    for c in build_candidates(base, [vh, vx]):
        assert c.fits == ["gdn.value_heads 3 -> 4 (a multiple of this base's 2 key heads)"], c.name


def test_synchronized_av_positions_count_as_half_visual():
    """The mixture key is ``av_sync`` (``data.mixture.MIXTURE_KEYS``); reading ``av`` counted none of it."""
    from types import SimpleNamespace

    mix = {"text_code": 50, "image": 0, "video": 0, "audio": 0, "av_sync": 50}
    st = SimpleNamespace(positions=1e9, seq_len_start=4096, seq_len_end=4096, effective_percent=mix,
                         sampling_percent=mix, warmup_positions=0, warmup_percent={})
    assert cap._stage_rows([st])[0][2] == pytest.approx(0.25)
    assert cap._visual_segments([st]) == [(1e9, pytest.approx(0.25))]
