"""The model can emit anchored edits and inspection calls: the schema-guided decoder produces valid
``timeline.apply_edit@3`` and ``media.inspect@1`` arguments (RESEARCH_2026-12 §6)."""

import json

import pytest
import torch

from m63_omni.agent import anchored_edit_tool, media_inspect_tool
from m63_omni.agent.jsonschema_lite import validate
from m63_omni.config import tiny
from m63_omni.data.tokenizer import train_bpe
from m63_omni.model.m63 import M63Omni
from m63_omni.runtime.session import Session
from m63_omni.runtime.structured import SchemaDecoder

CORPUS = ['{"op": "trim_at", "start": {"by": "anchor", "anchor": "word_end", "near_ms": 734200, "window_ms": 1500}}',
          "cut on the shot boundary after the word hello", "zoom into the lower third"] * 6


@pytest.mark.slow  # token-by-token constrained decoding of two nested schemas: about a minute on CPU
def test_decoder_emits_schema_valid_anchored_arguments():
    cfg = tiny(multimodal={"enabled": False})
    tok = train_bpe(CORPUS, cfg.model.vocab_size, cfg.model.special_tokens)
    torch.manual_seed(0)
    sess = Session(M63Omni(cfg).eval(), "t", "s")
    sess.ingest(tok.encode_ordinary("edit:"))
    for spec, optional in ((anchored_edit_tool(), ("media_index_id",)), (media_inspect_tool(), ("fps", "tokens_per_frame"))):
        for seed in range(2):
            d = SchemaDecoder(sess, tok, temperature=2.0, generator=torch.Generator().manual_seed(seed), max_array_items=1)
            value = d.value(spec.argument_schema, include_optional=optional)
            assert validate(value, spec.argument_schema) == [] and json.loads(d.text) == value
            assert all(k in value for k in optional)
