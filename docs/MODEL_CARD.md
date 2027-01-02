# Model card config — m63_omni

Config fingerprint: `sha256:c2b8068ee0a1f33256e4590ecd15f9dce1656383043dbb1602b3f8d814971139`  
Generated from code; do not edit by hand. Values are derived from configuration, not measured.

## Parameters (code-generated manifest)

| Component | Resident | Active per text token |
|---|---:|---:|
| routed_experts | 60.398B | 2.265B |
| shared_experts | 0.377B | 0.377B |
| gdn_mixers | 1.516B | 1.516B |
| gqa_mixers | 0.705B | 0.705B |
| norms | 0.000B | 0.000B |
| embedding | 0.537B | 0.000B |
| multimodal | 0.637B | 0.000B |
| mtp | 0.177B | 0.000B |
| routers_memory | 0.045B | 0.045B |
| tied LM head (shares embedding) | — | 0.537B when included |
| **total** | **64.392B** | **4.908B** (**5.445B** incl. head) |

Blueprint reference: 62.481B resident, 4.96B active excl. head, 5.501B incl. head.

## Backbone

- 48 blocks, pattern `['gdn', 'gdn', 'gdn', 'gated_gqa']` (36 GDN, 12 gated GQA)
- MoE: 160 x 640 routed + 1 shared, top-6, dropless; Sqrt(Softplus) router, normalised top-k weights x 1.5, bias balancing with vision and audio biases and a sequence-wise balance loss, no node limit, SwiGLU clamp 10
- Neural memory: anchors [16, 32, 48]

## State and serving arithmetic (BF16)

- GQA KV per token: 49,152 bytes (48 KiB)
- Per-session KV: 32K → 1.50 GiB, 128K → 6.00 GiB, 256K → 12.00 GiB
- Recurrent (GDN/KDA) state: 18.0 MiB per session
- Neural memory weights + momentum: 3.0 MiB per session
- Raw weights: bfloat16 128.78 GB (119.94 GiB), fp8 64.39 GB (59.97 GiB), int4 32.20 GB (29.98 GiB)
- NVFP4 routed experts by PTQ (router FP32, everything else BF16): 42.03 GB (39.14 GiB)
- MTP: depth 1, drafts up to 1 token(s) per step

## Training compute (derived, §8 curriculum)

- 6·N·D with the tied head: 1.552e+23 FLOPs over 4.75T positions
- Terms 6·N·D omits: MTP +13.1%, attention +18.1%, recurrent mixers +0.7%, vision encoder +4.7% (assumes 4 patches per visual position)
- Total 2.120e+23 FLOPs: h100_bf16 ~53 days on 256 GPUs, h100_fp8 ~38 days on 256 GPUs, b200_bf16 ~27 days on 256 GPUs, b200_mxfp8 ~20 days on 256 GPUs

## Limitations (always stated)

- Sparse activation reduces per-token expert compute, not resident checkpoint size.
- Adaptive video sampling is a budget policy; long-video detail can be missed.
- Neural memory is approximate and opaque; the event log is the source of truth.
- No benchmark claims: this card reports derived quantities only.
