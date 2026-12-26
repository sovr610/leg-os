"""Cross-group checks for the December 2026 research options (IMPLEMENTATION.md decision 21, "where groups meet").

Each group's own tests cover its option alone; these cover the places where two groups' changes meet in shared code.
"""

import json
from pathlib import Path

import pytest
import torch

from m63_omni.config import reference, tiny
from m63_omni.model.m63 import M63Omni
from m63_omni.model.manifest import build_manifest
from m63_omni.runtime import capacity as cap
from m63_omni.train.encoder_schedule import encoder_lr_multipliers, encoder_of
from m63_omni.train.muon import route_parameter
from m63_omni.train.tournament import _set_explicit, build_candidates, candidate_calibration
from m63_omni.train.trainer import Trainer, build_optimizer, synthetic_batch

ROOT = Path(__file__).resolve().parents[1]
ENC = {"encoder_lr_mult": 0.2, "encoder_layer_decay": 0.5, "encoder_schedule_audio": "on"}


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


def test_synchronized_av_positions_count_as_half_visual():
    """The mixture key is ``av_sync`` (``data.mixture.MIXTURE_KEYS``); reading ``av`` counted none of it."""
    from types import SimpleNamespace

    mix = {"text_code": 50, "image": 0, "video": 0, "audio": 0, "av_sync": 50}
    st = SimpleNamespace(positions=1e9, seq_len_start=4096, seq_len_end=4096, effective_percent=mix,
                         sampling_percent=mix, warmup_positions=0, warmup_percent={})
    assert cap._stage_rows([st])[0][2] == pytest.approx(0.25)
    assert cap._visual_segments([st]) == [(1e9, pytest.approx(0.25))]


def test_visual_fraction_indexes_the_mixture_keys():
    """One helper for both copies, indexing ``MIXTURE_KEYS``: a renamed key raises instead of counting 0."""
    from types import SimpleNamespace

    from m63_omni.data.mixture import MIXTURE_KEYS

    assert cap._visual_fraction(dict(zip(MIXTURE_KEYS, (50, 10, 10, 10, 20)))) == pytest.approx(0.3)
    renamed = {"text_code": 50, "image": 0, "video": 0, "audio": 0, "av": 50}
    st = SimpleNamespace(positions=1e9, seq_len_start=4096, seq_len_end=4096, effective_percent=renamed,
                         sampling_percent=renamed, warmup_positions=0, warmup_percent={})
    with pytest.raises(KeyError):
        cap._stage_rows([st])
    with pytest.raises(KeyError):
        cap._visual_segments([st])


def _attnres_loop_cfg(mode: str, max_passes: int):
    loop = {"enabled": True, "mode": mode, "first_layer": 1, "last_layer": 4, "max_passes": max_passes,
            **({"residual_scale": 0.5} if mode == "always" else {})}
    return tiny(multimodal={"enabled": False}, model={"residual": "block_attnres", "residual_blocks": 4},
                memory={"anchors": [8]}, loop=loop)


@pytest.mark.parametrize("mode,max_passes,passes", [("always", 2, None), ("always", 3, None), ("always", 3, 3),
                                                    ("optional", 2, 1), ("optional", 2, 2)])
def test_attnres_residual_bytes_count_the_blocks_each_loop_restart_closes(monkeypatch, mode, max_passes, passes):
    """Every restart of the looped block closes another AttnRes block that each position carries to the output."""
    from m63_omni.model import residual as R
    from m63_omni.model.card import model_card

    seen = []
    orig = R.ResidualStream.output

    def output(self, state):
        seen.append(len(state.sources()))
        return orig(self, state)

    monkeypatch.setattr(R.ResidualStream, "output", output)
    cfg = _attnres_loop_cfg(mode, max_passes)
    torch.manual_seed(0)
    with torch.no_grad():
        M63Omni(cfg).eval()(torch.randint(0, 400, (1, 5)), **({} if passes is None else {"loop_passes": passes}))
    d = cfg.model.hidden_size
    assert seen[-1] > cfg.model.residual_blocks + 1 or passes == 1
    assert cap.residual_stream_bytes_per_token(cfg, 1, loop_passes=passes) == seen[-1] * d
    no_loop = tiny(multimodal={"enabled": False}, model={"residual": "block_attnres", "residual_blocks": 4})
    assert cap.residual_stream_bytes_per_token(no_loop, 1) == 5 * d  # residual_blocks + 1
    card = model_card(cfg)
    assert card["residual"]["bytes_per_token_bf16"] == cap.residual_stream_bytes_per_token(
        cfg, loop_passes=cfg.default_loop_passes())
    assert card["loop"]["residual_bytes_per_token_bf16"] == {
        p: cap.residual_stream_bytes_per_token(cfg, loop_passes=p) for p in cfg.loop_pass_counts()}


def test_card_shows_attnres_residual_state_per_pass_for_the_optional_loop():
    from m63_omni.model.card import model_card_markdown

    opt = reference().replace(model={"residual": "block_attnres"}, memory={"enabled": False},
                              loop={"enabled": True, "first_layer": 13, "last_layer": 36, "max_passes": 2})
    one, two = (cap.residual_stream_bytes_per_token(opt, loop_passes=p) for p in (1, 2))
    assert (one, two) == (9 * 4096 * 2, 13 * 4096 * 2)  # the restart at layer 13 and the boundary at 37 close two more
    md = model_card_markdown(opt)
    assert "1 pass(es): " in md and "72 KiB residual state" in md and "104 KiB residual state" in md
    always = opt.replace(loop={"mode": "always", "residual_scale": 0.5})
    assert "104 KiB of residual state per position" in model_card_markdown(always)
    assert "residual state" not in model_card_markdown(opt.replace(model={"residual": "prenorm"}))


def test_nvfp4_lines_report_gpu_bytes_with_host_tables_apart(tmp_path, capsys):
    """NVFP4 weights stay GPU-only; the card and the CLI show the host-DRAM tables next to them."""
    from m63_omni.cli import main
    from m63_omni.model.card import model_card, model_card_markdown

    host = reference().replace(ngram={"enabled": True, "offload": "host"})
    m = build_manifest(host)
    card, q = model_card(host, m), cap.quantized_weight_bytes(host, m)
    raw, dram, nv = card["weights_bytes"]["bfloat16"], card["weights_bytes_host_dram"], card["weights_bytes_nvfp4_routed_experts"]
    assert dram == q["host_dram"] > 0 and nv == q["total"]
    assert raw - dram - nv == pytest.approx(q["saving"])
    md = model_card_markdown(host)
    assert (f"(router FP32, everything else BF16): {nv / 1e9:.2f} GB ({nv / cap.GiB:.2f} GiB) on GPU "
            f"(+ {dram / 1e9:.2f} GB BF16 n-gram tables in host DRAM)") in md
    ref = model_card(reference())
    assert ref["weights_bytes_host_dram"] == 0.0
    nv_ref = ref["weights_bytes_nvfp4_routed_experts"]
    assert (f"(router FP32, everything else BF16): {nv_ref / 1e9:.2f} GB ({nv_ref / cap.GiB:.2f} GiB)\n"
            in model_card_markdown(reference()))  # unchanged without a host offload

    path = tmp_path / "host.yaml"
    path.write_text("ngram: {enabled: true, offload: host}\n")
    assert main(["capacity", "--config", str(path)]) == 0
    out = capsys.readouterr().out
    bf16 = float(out.split("weights bfloat16: ")[1].split(" GB")[0])
    line = next(ln for ln in out.splitlines() if ln.startswith("weights NVFP4"))
    gpu = float(line.split(": ")[1].split(" GB")[0])
    tables = float(line.split("(+ ")[1].split(" GB")[0])
    saving = float(line.split("saves ")[1].split(" GB")[0])
    assert "on GPU (+ " in line and "BF16 n-gram tables in host DRAM)" in line and "vs BF16 on GPU)" in line
    assert bf16 - tables - gpu == pytest.approx(saving, abs=0.02)


def test_manifest_reports_the_default_pass_count_when_the_loop_changes_it(tmp_path, capsys):
    from m63_omni.cli import main
    from m63_omni.config import load_config
    from m63_omni.model.card import model_card, model_card_markdown

    smelt = load_config(ROOT / "configs" / "tournament" / "loop_smelt.yaml")  # always-on: 2 passes on every token
    second = load_config(ROOT / "configs" / "tournament" / "loop_second_pass.yaml")  # optional, starts at 1 pass
    for cfg in (smelt, second.replace(loop={"default_passes": 2})):
        m = build_manifest(cfg)
        ex, inc = m.per_token_active(cfg, include_head=False), m.per_token_active(cfg)
        assert inc > m.active_incl_head
        md = m.to_markdown(cfg)
        assert md.startswith("| Component | Resident | Active per text token, one pass |")
        row = f"| at the default pass count (2 passes) | — | **{ex / 1e9:.3f}B** (**{inc / 1e9:.3f}B** incl. head) |"
        assert md.endswith(row) and m.to_markdown().splitlines()[1:] == md.splitlines()[1:-1]
        d = m.to_dict(cfg)
        assert d["default_loop_passes"] == 2
        assert (d["active_per_token_default_passes_excl_head"], d["active_per_token_default_passes_incl_head"]) == (ex, inc)
        assert d["active_excl_head"] == m.active_excl_head  # the one-pass figure keeps its key
        assert model_card(cfg, m)["parameters"] == d and row in model_card_markdown(cfg)
    # one pass by default: the table is unchanged, and JSON consumers still get the loop-inclusive keys
    m2 = build_manifest(second)
    assert m2.to_markdown(second) == m2.to_markdown()
    assert m2.to_dict(second)["active_per_token_default_passes_incl_head"] == m2.active_incl_head
    ref = reference()
    mr = build_manifest(ref)
    assert mr.to_markdown(ref) == mr.to_markdown() and mr.to_dict(ref) == mr.to_dict()  # no loop: byte-identical

    path = tmp_path / "smelt.yaml"
    path.write_text(f"extends: {ROOT / 'configs' / 'tournament' / 'loop_smelt.yaml'}\n")
    assert main(["manifest", "--config", str(path)]) == 0
    assert "| at the default pass count (2 passes) |" in capsys.readouterr().out
    assert main(["manifest", "--json", "--config", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["default_loop_passes"] == 2
