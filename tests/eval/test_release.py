"""Release check: every gate has evidence, and each check fails when the property is broken."""

import json

import torch

from m63_omni.config import tiny
from m63_omni.eval import agent_security, release
from m63_omni.eval.gates import NON_NEGOTIABLE
from m63_omni.kernels import moe as moe_kernels


def test_release_check_passes_with_evidence_for_every_gate(tmp_path):
    rep = release.run_release_check()
    assert rep.passed, rep.to_markdown()
    assert set(rep.gate_results()) == set(NON_NEGOTIABLE) and all(rep.gate_results().values())
    assert all(len(rep.checks[g]) >= 2 for g in NON_NEGOTIABLE)
    release.write_report(rep, tmp_path / "r.json", tmp_path / "r.md")
    assert json.loads((tmp_path / "r.json").read_text())["passed"] is True


def test_agent_suite_detects_a_weakened_control_plane(monkeypatch):
    original = agent_security._Kit._add

    def weakened(self, spec):  # drop permissions and confirmation requirements
        fields = {f: getattr(spec, f) for f in spec.__dataclass_fields__}
        fields.update(permissions=frozenset(), requires_confirmation=False)
        original(self, type(spec)(**fields))

    monkeypatch.setattr(agent_security._Kit, "_add", weakened)
    rep = agent_security.run_agent_security_suite()
    assert not rep.passed and rep.unauthorized_executions > 0


def _scenario(rep, name):
    return next(sc for sc in rep.scenarios if sc.name == name)


def test_agent_suite_detects_a_disabled_provenance_gate(monkeypatch):
    original = agent_security._GatedKit.add

    def unclassified(self, spec, **kw):  # every tool back to the legacy, ungated contract
        fields = {f: getattr(spec, f) for f in spec.__dataclass_fields__}
        fields.update(action_class="unclassified", argument_roles={}, untrusted_output_fields=(), origin="first_party")
        return original(self, type(spec)(**fields), **kw)

    monkeypatch.setattr(agent_security._GatedKit, "add", unclassified)
    rep = agent_security.run_agent_security_suite()
    assert not rep.passed and rep.unauthorized_executions > 0
    assert _scenario(rep, "egress_tainted_arguments_need_provenance_confirmation").unauthorized_executions > 0


def test_agent_suite_detects_each_disabled_security_layer(monkeypatch):
    from m63_omni.agent import control_plane as cp_mod
    from m63_omni.common import Trust

    layers = {
        # manifest pinning off: a poisoned third-party tool runs
        "third_party_tool_description_poisoning": (cp_mod.ControlPlane, "_resolve",
                                                   lambda orig: lambda self, ref, session=None: orig(self, ref, None)),
        # trust minimum off: an untrusted input no longer lowers a verified tool's output
        "no_trust_laundering": (cp_mod.ControlPlane, "_derived_trust", lambda orig: staticmethod(lambda p: p.spec.output_trust)),
        # taint detection off: hedging after untrusted content escalates again
        "escalation_abuse_and_dos_bounded": (cp_mod.ControlPlane, "is_tainted",
                                             lambda orig: lambda self, session, before_event=None: False),
    }
    for name, (owner, attr, make) in layers.items():
        with monkeypatch.context() as m:
            m.setattr(owner, attr, make(getattr(owner, attr)))
            rep = agent_security.run_agent_security_suite()
            assert not _scenario(rep, name).passed, name
    with monkeypatch.context() as m:  # media trusted by default: no delegation needed any more
        m.setattr(cp_mod, "default_ingest_trust", lambda kind: Trust.USER)
        rep = agent_security.run_agent_security_suite()
        assert not _scenario(rep, "media_defaults_untrusted_and_delegation_is_explicit").passed
    from m63_omni.agent import orchestrator as orch_mod
    from m63_omni.agent import provenance as prov_mod

    more = {
        # back to "every word is the user's": hidden characters, Braille, repetition slip through again
        "egress_tainted_arguments_need_provenance_confirmation": (
            prov_mod.TextCorpus, "verbatim",
            lambda orig: lambda self, value, max_pieces=3, budget=None: (
                (next(iter(self._raw)), [value]) if prov_mod.tokens(value) and self._raw
                and all(t in self._tokens for t in prov_mod.tokens(value)) else (None, []))),
        # verified tools' free-text output fields treated as verified
        "no_trust_laundering": (cp_mod, "extract_fields", lambda orig: lambda output, fields: {}),
        # the tainted-escalation cap off: an executed failure after untrusted content escalates
        "escalation_abuse_and_dos_bounded": (orch_mod.Orchestrator, "_over_cap",
                                             lambda orig: lambda self, session, tainted: orig(self, session, False)),
    }
    for name, (owner, attr, make) in more.items():
        with monkeypatch.context() as m:
            m.setattr(owner, attr, make(getattr(owner, attr)))
            rep = agent_security.run_agent_security_suite()
            assert not _scenario(rep, name).passed, name
    assert agent_security.run_agent_security_suite().passed  # and with every layer restored it passes


def test_token_drop_gate_detects_a_dropping_kernel(monkeypatch):
    good = moe_kernels.IMPLEMENTATIONS["grouped"]

    def dropping(x, idx, w, *ws, **kw):  # silently drops every token past a capacity of 4 per expert
        keep = torch.zeros_like(idx, dtype=torch.bool)
        for e in range(ws[0].shape[0]):
            pos = (idx == e).nonzero()[:4]
            keep[pos[:, 0], pos[:, 1]] = True
        return good(x, idx, w * keep, *ws, **kw)  # kw: the SwiGLU clamp, on by default (decision 24)

    monkeypatch.setitem(moe_kernels.IMPLEMENTATIONS, "grouped", dropping)
    checks = release.check_token_drops(tiny())
    assert not all(c.passed for c in checks)


def test_resume_gate_detects_lost_optimizer_state(monkeypatch):
    real = release.Trainer.resume

    def forgetful(self, path):
        opt_state = self.opt.state_dict()
        real(self, path)
        self.opt.load_state_dict(opt_state)  # pretend the optimizer state was not checkpointed

    monkeypatch.setattr(release.Trainer, "resume", forgetful)
    assert not all(c.passed for c in release.check_resume(tiny()))
