# `emote` Branch Implementation Plan — Pre-Reply Relationship, Emotion & Expression Engine for `VARRYUP_SIA`

> **For agentic workers:** Execute task-by-task in order, verifying each step and committing after each task passes.

**Goal:** Implement dynamic per-character relationship, emotion, speech-tone, and expression tracking in `VARRYUP_SIA` (`emote` branch) using a C# server-authoritative state machine with Pre-Reply synchronous judging, atomic JSON persistence, and shared `moe/` vocabulary/format/eval alignment.

**Architecture:** `ExaChat` (.NET 10, zero NuGet packages, Native AOT-safe `System.Text.Json.Nodes`) owns a 7-dimension relationship model (`affection`, `trust`, `chemistry`, `comfort`, `respect` → 5-axis `warmth` across 6 stages + independent `curiosity` & `tension`), persisted per character in `relationships/<char>.json`. On each user turn, `EmoteChatSession` acquires a per-session `SemaphoreSlim`, checks for external JSON edits, runs `RulePrescreen` + `PreTurnJudge` (`cache_prompt: false`, JSON schema, fail-safe timeout), clamps/applies deltas in `RelationshipState`, saves JSON atomically, fires `StateUpdated` before streaming starts, sets `ExaChatClient.State` (keeping `system` immutable for KV cache), and streams the reply. Python (`moe/`) and C# share `moe/format/state_vocab.json`.

**Tech Stack:** .NET 10, Python 3 stdlib, `git`, `gh` CLI.

**Spec:** `docs/superpowers/specs/2026-12-10-emote-relationship-design.md`

---

## Global Constraints
- Zero external NuGet packages in `csharp/ExaChat/ExaChat.csproj`; explicit `using` statements and `JsonNode`/`JsonObject` (Native AOT-safe); `JavaScriptEncoder.UnsafeRelaxedJsonEscaping` for readable Korean JSON.
- Preserve backward compatibility for `ChatModelHost`, `ExaChatClient`, `Program.cs` (`--selftest`, `--ctxtest`, `host`), and `moe/scripts/tsv_to_turns.py` default behavior (`[상태] 버전=v1` and `--check`).
- Follow `moe/README.md §0`: `Player`/`*player*` only, no synthetic dialogue augmentation, UTF-8 without BOM + LF endings for `moe/`.
- Never emit numeric stat values in prompt `[상태]`.
- `PreTurnJudge` must use `"cache_prompt": false` and keep `system` immutable.

## Tasks
- [x] **Task 1:** Clone `puregrass01/VARRYUP_SIA`, checkout `emote`, update `.gitignore` (`relationships/`), commit spec & plan docs.
- [ ] **Task 2:** Create `moe/format/state_vocab.json`; update `moe/format/INPUT_FORMAT.md`, `moe/scripts/tsv_to_turns.py` (`--include-emote`), and `moe/eval/eval_questions.tsv` (`q26`–`q30`); run `--check` tests and commit.
- [ ] **Task 3:** Extend `ChatModelHost.cs` (`CacheRamMb`, `LoraAdapters` with Windows colon check, `BuildServerArguments`) and `ExaChatClient.cs` (`LoraId`, `LoraScale`, `GetRecentHistory`, `internal BuildRequest`); build and commit.
- [ ] **Task 4:** Implement `StateVocab.cs` and `RelationshipState.cs` (7-dim math, 6 stages, strain/breakup/scar/reconcile, atomic JSON `RelationshipStore`); build and commit.
- [ ] **Task 5:** Implement `PreTurnJudge.cs` (0ms `RulePrescreen`, `<think>`/fence stripping, hostility floor, JSON-schema judge + fail-safe) and `EmoteChatSession.cs` (`SemaphoreSlim`, live external JSON reload, Pre-Reply `StateUpdated`, `ApplyExternalEventAsync`, `SetStoryVersionAsync`); build and commit.
- [ ] **Task 6:** Add `--emotetest` (offline suite covering all 5 review focus edge cases) and `--emotelive` to `Program.cs`; verify Release build, `--emotetest`, `build_dataset.py --check`, `tsv_to_turns.py --check`; commit and push `origin emote`.
