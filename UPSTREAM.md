# Work carried on `integrate/v0.8.8` that is not in jundot/omlx

Release base: `jundot/omlx` tag `v0.8.8` (9e7ef0703f902d0bbcdd5e61f707aef590cc9359).
`integrate/v0.8.8` = `origin/local` (2b7a88f3, fork patches on v0.7.0) merged `--no-ff` with
`v0.8.8` (8ad1e457), then `topic/py314-transformers-5.27` (13dd0ca0) merged `--no-ff` (03d7fa80).
Not tagged. Upstream `main` is not merged.

## Fork patch disposition against v0.8.8

| Fork commit(s) | Topic | Disposition on v0.8.8 | Evidence / status |
|---|---|---|---|
| `a61a49a7`, `cd40c395` | `topic/chat-template-no-double-bos` (#3) | kept, reworked: `template_owns_bos()` and `encode_rendered_prompt()` in `utils/tokenizer.py`; prefix-token cache kept | `test_utils_tokenizer`, `test_batched_engine`, `test_rendered_prompt_count_sites` pass on Python 3.14.11 + transformers 5.27.1 |
| `0550c73e` | `topic/vlm-count-one-bos` (#9) | kept | `test_vlm_engine` passes (5.27.1) |
| `0ecc0dc7` | `topic/cluster-shim-non-text` (#11) | kept | upstream v0.8.8 still reads without the non-text guard; `test_cluster_worker_shim` passes (5.27.1) |
| `d13a230c`, `98c6939d`, `22417628` | `topic/qwen35-gdn-prework-guard` (#7) | kept as a guard; **OPEN** (see below) | the guard skips the prework when `_qwen3_5_advance_left_padding_info` / `_qwen3_5_advance_lengths_info` are missing from `mlx_vlm.models.qwen3_5.language` |
| `53aaa0dc` | `topic/mllm-no-double-bos` (#8) | superseded: upstream `7a4ea399` (#4508) moved DFlash into the batched engines and removed `engine/dflash.py`; the BOS rule is covered by `TestBatchedEngineChatBos` | upstream tag + merge conflict resolution (8ad1e457) |

### Open: Qwen GDN prework on the mlx-vlm pin

`mlx-vlm` commit `86859618` ("Fix incorrect optimization in Qwen3.5 left padding for batches")
removed `_qwen3_5_advance_left_padding_info`; it is absent from the pinned `36494b42`.
The fork guard therefore disables the prework on the pin (warning logged, patch not applied).
`tests/test_qwen35_gdn_prework.py` asserts the helper-era behavior: 193 of 266 tests fail on
this tree (Python 3.14.11, transformers 5.27.1). The same file passes 262/262 on the pure
`v0.8.8` tag in the same venv. Decision needed: retire the prework (supersede with evidence
from `86859618`) or keep it guarded and rewrite those tests to the skip contract. The tests
are not re-pinned.

## Dependency bounds (release + topic)

| Dependency | Declared on this tree | Upstream v0.8.8 | Note |
|---|---|---|---|
| Python | `>=3.11,<3.15` | `>=3.11,<3.14` | Topic `13dd0ca0` |
| mlx | `==0.32.5` | `==0.32.5` | unchanged |
| mlx-lm | git `0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d` (0.32.3.dev8) | same | not a release tag |
| mlx-vlm | git `Neywa-Labs/mlx-vlm@36494b42` (0.8.1) | same | see open item |
| mlx-audio | git `Neywa-Labs/mlx-audio@a6fd88e3` | same | |
| mlx-embeddings | git `32981fa` | same | |
| transformers | `>=5.25.0,<5.28` | `>=5.25.0,<5.26` | cohort target 5.27.1 |
| tokenizers | `>=0.23.1,<1.0` | `>=0.19.0` | 0.23.1 floor from transformers 5.27.1; 1.0.0 blocked |
| huggingface-hub | `>=1.19.0` | same | unchanged |
| numpy | `>=1.24.0,<2.4` | same | unchanged |
| torch | `==2.15.0` (extra) | same | unchanged |

MacPorts Portfile (`py314-omlx-local`) must: accept Python 3.14; use transformers 5.27.1 and
tokenizers 0.23.3 (not 1.0.0); keep mlx 0.32.5 and the mlx-lm/mlx-vlm local providers.

## Tests run (this tree)

- Environment: `/tmp/llm1127/omlx-venv` (Python 3.14.11 from `/opt/local/bin/python3.14`,
  transformers 5.27.1, tokenizers 0.23.3, mlx 0.32.5, mlx-lm 0.32.3.dev8, mlx-vlm 0.8.1 from
  `36494b42`). Not the installed MacPorts interpreter (no transformers/mlx-lm/mlx-vlm there).
- `pytest -q -p no:cacheprovider` on `test_utils_tokenizer`, `test_batched_engine`,
  `test_vlm_engine`, `test_rendered_prompt_count_sites`, `test_cluster_worker_shim`,
  `test_qwen35_gdn_prework`: 421 passed, 193 failed/errored (all in
  `test_qwen35_gdn_prework.py`, see open item).
- Pure `v0.8.8` tag, same venv: `test_qwen35_gdn_prework.py` 262 passed.
- Full suite not run.
