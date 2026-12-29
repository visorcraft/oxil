# Add MongrelKV v1/v2 Sparse KV & Hybrid Recurrent-State Support to OXIL

## Summary

Adds opt-in, fail-closed **MongrelKV** binary page support to OXIL by consuming the canonical open-standard [`mongrelkv`](https://github.com/VisorCraft/MongrelKV) Rust crate directly (**zero duplicated wire codec code**).

Supported formats and architecture behavior:

| Format | Target Architecture | Behavior in OXIL |
|---|---|---|
| **`MKKV` v1 / v2** (sparse global-only e.g. Bolt `fa_5_11_17_23`, mixed `l23q8_restq4` Q4/Q8 G32, FP64 RoPE rebasing, empty-SWA isolation) | `Universal` (`Gemma2/3`, `Bolt`, `Llama`, `Qwen2/3`, `Muse Glimmer`, `Mistral`) | Full parsing, security verification, mixed-precision dequantization, FP64 RoPE rebasing, multi-page composition, empty-SWA non-pollution tracking, and CPU pool hydration in `oxil-mongrelkv`. On live `UniversalAppState`, validates and fails closed with HTTP 400 (`unsupported_mongrel_kv_runtime`) until `DirectUnivEngine` exposes host-to-GPU KV buffer uploads rather than silently ignoring injected prefixes. |
| **`MHSP` v1 / v2** (`Qwen4` hybrid GDN + QSA + PLE, `3.22x` disk-quant `Int8Group32`/`Bf16` restored once to FP32) | `Qwen4` (`qwen4_moe`) | Full end-to-end hydration into OXIL's `Qwen4Cache` (`GdnLayerCache` FP32 `recurrent_state` `[1, Hv, Dv, Dk]`, `conv_state`, `ple_conv_state`, `ple_token_history`, `AttentionLayerCache` KV + `pooled_index_keys` + `raw_index_tail` + exact 1-stage QSA override), isolated execution in `oxil-engine` bypassing `HotSessionPool`/`HypicStore`/speculative rollback, and zero-scrubbing on turn end. Fails closed if `--kv-quant tq4` is active. |
| **`CHSP` v1 / v2** (`Cascade 3` hybrid Mamba-2 + pure-NoPE attention, `3.42x` disk-quant FP32 restore, `rope_dim = 0`) | `Cascade 3` (`OxilTargetArchitecture::Cascade3`) | Full verified hydration + `CascadeCpuCache` in `oxil-mongrelkv` preserving pure-NoPE `rope_dim = 0`. Fails closed with HTTP 400 `UnsupportedArchitecture` on `Qwen4`, `Universal`, and `Mistral 5` since OXIL does not currently include a Cascade 3 Mamba-2 Metal backend. |
| Any MongrelKV format | `Mistral 5` (`mistral5_nemochonk`) | Fails closed with HTTP 400 `UnsupportedArchitecture` when `mongrel_kv_page(s)` is provided; zero overhead when omitted. |

> **Dependency Note (Local vs Upstream):** The workspace `Cargo.toml` currently references the sibling checkout `mongrelkv = { path = "../mongrelkv/rust" }` for offline local development and conformance testing. Before merging upstream, swap that single line in root `Cargo.toml` to `mongrelkv = { git = "https://github.com/VisorCraft/MongrelKV" }` (or a published crates.io version).

---

## Architecture

### New Platform-Independent Workspace Crate: `crates/oxil-mongrelkv`

Because `oxil-metal` and `oxil-backend` depend on macOS-only Apple Metal / `libmlx` frameworks, all cross-platform MongrelKV policy, request parsing, security verification, architecture compatibility checks, dequantization/RoPE hydration, prefix-cache isolation, and HTTP 400 validation live in a pure-Rust zero-Metal workspace crate (`crates/oxil-mongrelkv`), keeping every source file under OXIL's 400-line target:

- `src/policy.rs`: Opt-in `MongrelKvServerConfig` (`--enable-mongrel-kv-dir`), redacted `Debug` for HMAC keys, auto-loading `<model_dir>/mindfall_base_fingerprint.json` via `O_NOFOLLOW` bounded I/O, and non-weakening per-request policy merging.
- `src/request.rs`: `MongrelKvPageSpec` (string or `#[serde(deny_unknown_fields)]` object), `MongrelKvRequestInput` (`is_present()` `O(1)` fast path), and fail-closed server-side `system_prompt_sha256` derivation for OpenAI, Anthropic, and Responses payloads (rejecting non-text blocks inside system messages and hashing `""` when omitted).
- `src/arch.rs` & `src/arch_hybrid.rs`: `OxilTargetArchitecture` (`Qwen4Moe`, `Universal`, `Mistral5`, `Cascade3`) and strict layer/head-dim/SWA/NoPE/RoPE validators.
- `src/hydrate.rs`, `src/hydrate_io.rs`, `src/hydrate_mkkv.rs`, `src/hydrate_hybrid.rs`: Confined path + sidecar loading, canonical `mongrelkv` decoding/dequantization/FP64 RoPE rebasing, contiguous multi-page `MKKV` tiling, and `CacheIsolationToken` derivation.
- `src/pool.rs`: Atomic two-phase CPU pools (`SparseKvCpuPool`, `Qwen4CpuCache`, `CascadeCpuCache`) with zero-scrub eviction and `IsolatedPrefixCache`.
- `src/http.rs`: Deterministic HTTP 400 JSON error mapping (`mongrel_kv_error_response`) and zero-overhead `resolve_openai_mongrel_kv` / `resolve_anthropic_mongrel_kv` helpers.

### Minimal Surgical Wiring Across OXIL Crates

- **`oxil-kv`**: Re-exports `CacheIsolationToken` and `escape_standard_cache_key` alongside `HypicStore` / `ChunkMatcher`.
- **`oxil-models`**:
  - `src/qwen4/mongrelkv.rs`: `qwen4_target_geometry`, `hydrate_qwen4_cache_from_mhsp`, `prefill_qwen4_from_mhsp`, and `scrub_qwen4_cache`.
  - `src/univ/mongrelkv.rs`: `universal_target_geometry` mapping `UniversalConfig` + `UnivLayerSchedule` into `UniversalTargetGeometry`.
- **`oxil-engine`**:
  - `src/types.rs` & `src/runtime.rs`: Optional `mongrel_kv: Option<HydratedPrefixPlan>` on `ChatInferenceRequest` and `qwen4_geometry` on `LoadedModelInfo`.
  - `src/mongrelkv_prefill.rs`, `src/single_turn.rs`, `src/worker.rs`, `src/batch_scheduler.rs`: Dedicated isolated solo execution path for MongrelKV requests (`preserve_existing_hot = true`, bypasses `HotSessionPool` lookup/save, bypasses `HypicStore` lookup/SSD recording, disables `WaitingPrefixQueue` coalescing and packed batching, disables speculative `DFlash2`/`MTP` rollback over injected prefixes, scrubs live `Qwen4Cache` on turn end). Zero overhead when `mongrel_kv` is `None`.
- **`oxil-server`**:
  - `src/mongrelkv.rs` & `src/main.rs`: Opt-in `--enable-mongrel-kv-dir` (repeatable) and policy flags (`--mongrel-kv-expected-base-fingerprint`, `--mongrel-kv-expected-system-prompt-sha256`, `--mongrel-kv-hmac-key-env`, `--mongrel-kv-require-manifest`, `--mongrel-kv-require-checksum`, `--mongrel-kv-require-system-prompt-sha256`, `--mongrel-kv-require-base-fingerprint`, `--mongrel-kv-strict-bolt-geometry`).
  - `src/schema.rs`, `src/schema_anthropic.rs`, `src/responses.rs`, `src/openai.rs`, `src/anthropic.rs`, `src/univ_routes.rs`, `src/mistral5_routes.rs`, `src/mistral5_anthropic.rs`: Opt-in `mongrel_kv_page` / `mongrel_kv_pages` across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.
- **`oxil-cli`**: Supports optional `OXIL_MONGREL_KV_DIR` forwarding to `--enable-mongrel-kv-dir` (without duplicating explicit CLI flags).

---

## Security & Prefix-Cache Isolation Model

Enforces every invariant from `MongrelKV/spec/SECURITY.md`:

1. **Disabled by default (fail closed):** Without `--enable-mongrel-kv-dir <DIR>`, any request containing `mongrel_kv_page` or `mongrel_kv_pages` returns HTTP 400 (`mongrel_kv_disabled`) immediately without touching the filesystem.
2. **Confined bounded regular-file I/O:** Delegates to `mongrelkv::resolve_confined_path` (component-wise symlink rejection, `..` traversal rejection, NUL-byte rejection, canonical prefix check) and `mongrelkv::read_bounded_regular_file` (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, `S_ISREG` check, bounded read ceiling so FIFOs/devices/oversized files fail immediately without blocking). Adjacent `.manifest.json` and `.raw` sidecars use the exact same confined loader.
3. **Cryptographic provenance:** Enforces IEEE CRC32, SHA-256, RFC 2104 HMAC-SHA256, combined `.raw` + page checksum (`SHA256(raw || 0x01 || page)`), server-derived `system_prompt_sha256`, and `base_fingerprint.vo_basis_sha256` (+ `is_oscar_rv_folded`) with mandatory manifest provenance (client-only echo without manifest fails closed).
4. **Prefix-cache isolation:** Every hydrated plan carries a cryptographic `mongrelkv:<sha256>` isolation salt (`compute_prefix_cache_isolation_salt`) with `bypass_prefix_cache = true`, `skip_cache_insert = true`, and `skip_ssd_hypic = true`. Standard requests attempting to spoof `mongrelkv:` salts are escaped via `escape_standard_cache_key` (`standard:mongrelkv:...`).
5. **Zero overhead when disabled:** Requests omitting `mongrel_kv_page` and `mongrel_kv_pages` exit after a single `Option::is_some` check with zero heap allocations and zero filesystem I/O.

---

## Verification

### Verified on Linux Host

Because `oxil-metal` and `oxil-backend` compile Apple Objective-C++ Metal shaders and link macOS `libmlx.dylib`, Linux CI verifies the pure-Rust `oxil-mongrelkv` and `oxil-cli` crates, formatting, and workspace line limits:

```bash
cargo fmt --all -- --check
./scripts/check_line_limits.sh
cargo clippy -p oxil-mongrelkv -p oxil-cli --all-targets -- -D warnings
cargo test -p oxil-mongrelkv -p oxil-cli
```

Results:
- `oxil-mongrelkv` integration suite (`tests/mongrelkv_integration.rs`): **12/12 passed**, covering:
  - **11/11** official positive conformance vectors (`5` MKKV v1/v2 incl. `fa_5_11_17_23` mixed `l23q8_restq4`, `3` MHSP v1/v2, `3` CHSP v1/v2) verified **0-ULP bit-exact** against `conformance/vectors.json` SHA-256 hashes + SWA non-pollution + atomic staging + zero-scrub.
  - **24/24** official adversarial negative conformance vectors failing closed.
  - **3/3** official FP64 RoPE conformance vectors (`gemma4_proportional`, `neox`, `norm`) bit-exact + `captured_token_origin` (`P_orig`) relative `delta_pos = pos_offset - P_orig` rebasing (zero-shift, negative-shift, and SWA fail-closed) + multi-page `MKKV` composition & invalid-offset/SWA/K-norm fail-closed guards.
  - Circular 64-entry `MHSP` `indexer_ring` extraction (`(n_pos - rem + m) & 63`, including wraparound past 64), exact `ngram_size - 1` `ple_token_history` windowing with EOS left-padding, partial `MHSP` layer rejection (missing `INDEXER`/`CONV`/`GDN`), and FP16/BF16 narrowing overflow rejection (`|v| > 65504`).
  - Golden HMAC (`4490e62d...`), full bound security bundle with auto-discovered `mindfall_base_fingerprint.json`, **5/5** official negative security vectors, cross-tenant composition rejection, manifest-backed isolation salt derivation, and multimodal + MongrelKV rejection.
  - Full `UnsupportedArchitecture` matrix (`CHSP` rejected on `Qwen4`/`Universal`/`Mistral5`, `MHSP` rejected on `Universal`/`Mistral5`/`Cascade3`, `MKKV` rejected on `Qwen4`/`Mistral5`/`Cascade3`).
  - Filesystem confinement tests: `..` traversal, out-of-tree absolute path, direct & intermediate directory symlinks, symlinked `.manifest.json` sidecar, NUL byte, and Unix `mkfifo` non-blocking rejection.
  - Prefix-cache isolation & `mongrelkv:` salt-spoofing resistance.
  - End-to-end Axum HTTP server tests across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` (disabled -> 400, valid -> 200, wrong/omitted/non-text system prompt -> 400, client-smuggled digest -> 400, unknown field -> 400, mutual exclusivity -> 400, traversal -> 400, `CHSP` on Universal -> 400).
- `oxil-cli` unit suite: **92/92 passed** (including `OXIL_MONGREL_KV_DIR` forwarding and deduplication).
- `cargo clippy --locked -p oxil-mongrelkv -p oxil-cli --all-targets -- -D warnings`: **0 warnings** under OXIL's strict workspace lints (`missing_docs`, `clippy::pedantic`, `deny(unwrap_used, expect_used, panic, todo, unimplemented, dbg_macro)`).
- `./scripts/check_line_limits.sh`: **OK** (every source file `<= 800` lines; every new `oxil-mongrelkv` source file `<= 425` lines).

### macOS Apple Silicon Runtime Scope (Not Executed on Linux)

Full workspace compilation and live Metal/MLX GPU execution of `oxil-metal`, `oxil-backend`, `oxil-kv`, `oxil-models`, `oxil-engine`, `oxil-server`, and `oxil-bench` require macOS with Apple Metal and `libmlx.dylib`:

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
