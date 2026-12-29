# Work carried on `local` that is not in jundot/omlx

Release base: `jundot/omlx` tag `v0.8.8` (9e7ef0703f902d0bbcdd5e61f707aef590cc9359).
`integrate/v0.8.8` = `origin/local` (2b7a88f3, fork patches on v0.7.0) merged `--no-ff` with
`v0.8.8` (8ad1e457), then `topic/py314-transformers-5.27` (13dd0ca0) merged `--no-ff` (03d7fa80),
then the qwen35 guard revert (7b16a1bd), then this file, then `topic/bos-partial-prefix` merged
`--no-ff` (48c5d8e0). Tagged `v0.8.8-local01` on `local`. Upstream `main` is not merged.
`integrate/v0.8.8-local02` = that `local` (eb7b2980) with the four 2026-12-26 topics below, each cut
from `v0.8.8` and merged `--no-ff`. Tagged `v0.8.8-local02` on `local`.
`integrate/v0.8.8-local03` = that `local` (8a5c45dd) with four more commits of `topic/forced-tool-choice` merged `--no-ff`.
`integrate/1124-answer-stop` = `v0.8.8-local03` with `topic/1124-answer-stop` (cut from `v0.8.8`) merged `--no-ff`.

## Fork patch disposition against v0.8.8

| Fork commit(s) | Topic | Disposition on v0.8.8 | Evidence / status | Upstream status |
|---|---|---|---|---|
| `a61a49a7`, `cd40c395` | `topic/chat-template-no-double-bos` (#3) | kept, reworked: `template_owns_bos()` and `encode_rendered_prompt()` in `utils/tokenizer.py`; prefix-token cache kept | `test_utils_tokenizer`, `test_batched_engine`, `test_rendered_prompt_count_sites` pass (see Tests) | not submitted; nothing posted upstream before soak (ADR-0008; eejd/py-omlx#1) |
| `0550c73e` | `topic/vlm-count-one-bos` (#9) | kept | `test_vlm_engine` passes | not submitted; nothing posted upstream before soak (ADR-0008; eejd/py-omlx#1) |
| `0ecc0dc7` | `topic/cluster-shim-non-text` (#11) | kept | upstream v0.8.8 still reads without the non-text guard; `test_cluster_worker_shim` passes | not submitted; nothing posted upstream before soak (ADR-0008; eejd/py-omlx#1) |
| `d13a230c`, `98c6939d`, `22417628` | `topic/qwen35-gdn-prework-guard` (#7) | superseded, reverted in `7b16a1bd` | the guard required `_qwen3_5_advance_left_padding_info` (present up to `86859618^`), which no mlx-vlm revision in use exports (`36494b42` 0.8.1, `0.8.3-local01`, `integrate/v0.8.6` e8fed8d9 export only `_qwen3_5_advance_lengths_info`). Upstream mlx-vlm `86859618` ("Fix incorrect optimization in Qwen3.5 left padding for batches") removed the left-padding helper; upstream v0.8.8 prework needs only the lengths helper. Revert is clean; no `_qwen3_5_advance_left_padding_info` reference remains in `omlx/` or `tests/` except upstream's `getattr(..., None)` probe in `omlx/patches/qwen35_ane_prefill.py`. | not submitted; reverted before any submission |
| `53aaa0dc` | `topic/mllm-no-double-bos` (#8) | superseded: upstream `7a4ea399` (#4508) moved DFlash into the batched engines and removed `engine/dflash.py`; the BOS rule is covered by `TestBatchedEngineChatBos` | upstream tag + merge conflict resolution (8ad1e457) | not submitted; covered by upstream #4508 |
| `29785f6e` | `topic/bos-partial-prefix` (seeded from the integrate head: the BOS code exists only in the merge resolution) | new: distributed partial chat sends rendered text; shared system-prefix ids use `encode_rendered_prompt` | two distributed regressions and one prefix regression | not submitted; nothing posted upstream before soak (ADR-0008) |
| `70605d1d` | `topic/mlx-vlm-trust-remote-code` | new: the three `get_model_and_args` wrappers pass loader arguments on. mlx-vlm 0.8.6 adds `trust_remote_code`; without this, Qwen4 does not load and other VLMs fall back to the text engine | wrapper test fails on `v0.8.8`, passes here; macports-ports-local#2276 | not submitted; upstream pins mlx-vlm 0.8.1, where it does not occur |
| `65c92908`, `f49ea913` | `topic/mlx-headers-fallback` | new: NAX kernels (MoE gather, packed Qwen3.5, GLM-5 decode) find the headers of a system MLX of the running version, and stay off without them. `minimax_m3_vl/msa.py` still looks in the package only and falls back | on an M5 Pro with MacPorts MLX 0.32.5 the kernel tests go from 526 failed to 625 passed | not submitted |
| `91dc47ed`, `75305430`, `66b36dbc`, `035f932f`, `f5c229a3`, `93790b27` | `topic/forced-tool-choice` | adopted from jundot/omlx@2e5b36fc (Hu Di, with JarJarFran, PR #6138): `tool_choice` `required` and named functions are honoured on `/v1/chat/completions` for the `qwen3_coder` and `json_tools` formats; other formats get a 400. `75305430` is ours: logprobs, first-token time and the token limit. `66b36dbc` to `93790b27` are ours: a `required` reply holds only calls that name offered tools (needs xgrammar) | the PR's tests and five of ours pass | open: jundot/omlx#6138, issue #2877. Retire when merged |
| `8df2fb09` | `topic/qwen4-partial-turn` | adopted from jundot/omlx@a7dc5e27 (Jan Schermer, #6661): Qwen4 continues a partial assistant turn. Forced calls on Qwen4 need it | its tests pass | merged upstream after v0.8.8; drops out with the next release merge |
| `fdae9841`..`807998f0` | `topic/1124-answer-stop` (#16) | new: with separate reasoning, client stops match only in the answer (close marker, answer-opening blank lines, length-cap flush, Muse Glimmer, Cohere2 MoE); distributed chat refuses `stop` with 400 for gpt_oss and while the prompt leaves reasoning open | scheduler, server, engine, parser and distributed tests pass; no real model yet | not submitted |

Known limitation (same as v0.8.8): on the distributed partial path the remote `/v1/completions`
adds default special tokens to the rendered text, so a template that emits BOS itself gets two.
Stripping BOS on the client would leave tokenizers that add none without it.

## Dependency bounds (release + topic)

| Dependency | Declared on this tree | Upstream v0.8.8 | Note |
|---|---|---|---|
| Python | `>=3.11,<3.15` | `>=3.11,<3.14` | topic `13dd0ca0` |
| mlx | `==0.32.5` | `==0.32.5` | unchanged |
| mlx-lm | git `0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d` (0.32.3.dev8) | same | not a release tag; cohort provider is `origin/local` (`v0.32.2-local11`, 857838e) |
| mlx-vlm | git `Neywa-Labs/mlx-vlm@36494b42` (0.8.1) | same | cohort provider is `integrate/v0.8.6` (e8fed8d9) |
| mlx-audio | git `Neywa-Labs/mlx-audio@a6fd88e3` | same | |
| mlx-embeddings | git `32981fa` | same | |
| transformers | `>=5.25.0,<5.28` | `>=5.25.0,<5.26` | cohort target 5.27.1 |
| tokenizers | `>=0.23.1,<1.0` | `>=0.19.0` | `0.23.1` floor from transformers 5.27.1; 1.0.0 blocked |
| huggingface-hub | `>=1.19.0` | same | unchanged |
| numpy | `>=1.24.0,<2.4` | same | unchanged |
| torch | `==2.15.0` (extra `transformers`) | same | unchanged. The extra pins torch, so the port must not require that extra as declared |

MacPorts Portfile (`py314-omlx-local`) must: accept Python 3.14; use transformers 5.27.1 and
tokenizers 0.23.3 (not 1.0.0); keep mlx 0.32.5 and the mlx-lm/mlx-vlm local providers.

## Tests run (this tree, head 48c5d8e0)

- Affected set: `tests/test_utils_tokenizer.py`, `test_batched_engine.py`, `test_vlm_engine.py`,
  `test_rendered_prompt_count_sites.py`, `test_cluster_worker_shim.py`, `test_qwen35_gdn_prework.py`.
- (a) `/tmp/llm1127/omlx-venv` (Python 3.14.11 from `/opt/local/bin/python3.14`; transformers
  5.27.1, tokenizers 0.23.3, mlx 0.32.5, mlx-lm 0.32.3.dev8, mlx-vlm 0.8.1 from `36494b42`):
  `python -m pytest -q -p no:cacheprovider <set>`: **610 passed, 0 failed**.
- (b) same venv with `PYTHONPATH=/tmp/llm1127/cohort-providers`, containing `mlx_lm` from
  `/hive-cache/worktrees/py-mlx-lm-1127` `origin/local` (857838e, `git archive`) and `mlx_vlm` from
  `py-mlx-vlm-1127` `integrate/v0.8.6` (e8fed8d9, `git archive`). `mlx_lm/_version.py` was generated
  from `git describe` (`v0.32.2-local11`) because setuptools-scm output is absent from the archive.
  Only the package directories were copied: the archive's top-level `tests/` shadowed omlx's package.
  Import paths confirmed: `/tmp/llm1127/cohort-providers/mlx_lm/...` and `.../mlx_vlm/...`.
  Result: **610 passed, 0 failed**.
- Pure `v0.8.8` tag, same venv: `test_qwen35_gdn_prework.py` 262 passed (before the revert).
- Full suite not run.
- Review round (head 48c5d8e0, `topic/bos-partial-prefix` 29785f6e/dbc4c223 merged `--no-ff`), same venv (a):
  6-file affected set: **611 passed, 0 failed**. Plus `test_distributed_engine.py`,
  `test_cluster_dashboard_active_models.py`, `test_cluster_engine_pool.py`: **702 passed in total, 0 failed**
  (`/tmp/llm1127/omlx_review_final.txt`). The cohort-provider run (b) was not repeated on this head.
- New regressions (partial distributed chat x2, system-prefix BOS x1) fail on `ee26e3a8` and pass on `48c5d8e0`.
