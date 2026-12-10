using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace ExaChat;

public sealed record TurnStateSnapshot(
    RelationshipState State,
    StageDefinition Stage,
    ExpressionDefinition Expression,
    string PromptState,
    JudgeOutcome? Judge);

public sealed record TurnResult(
    string Reply,
    TurnStateSnapshot Snapshot,
    Timings? Timings,
    string? FinishReason);

/// <summary>
/// Pre-Reply 동기 판정 + 관계 JSON 영속화 + ExaChatClient 스트리밍을 직렬화해 조율하는 세션 오케스트레이터.
/// </summary>
public sealed class EmoteChatSession : IDisposable
{
    readonly ExaChatClient _chat;
    readonly PreTurnJudge _judge;
    readonly string _characterId;
    readonly string _filePath;
    readonly StateVocab _vocab;
    readonly SemaphoreSlim _turnLock = new(1, 1);

    string _storyVersion;
    string? _lastSavedJson;

    public RelationshipState CurrentState { get; private set; }
    public bool EnableLlmJudge { get; init; } = true;
    public bool PrefixPlayerSpeaker { get; init; } = true;
    public TurnResult? LastTurnResult { get; private set; }

    /// <summary>Pre-Reply 판정 및 JSON 저장이 끝난 직후, 본 응답 스트리밍 시작 전에 발행된다.</summary>
    public event Action<TurnStateSnapshot>? StateUpdated;

    public EmoteChatSession(
        ExaChatClient chat,
        PreTurnJudge judge,
        string characterId,
        string storyVersion,
        string relationshipFilePath,
        StateVocab? vocab = null)
    {
        _chat = chat;
        _judge = judge;
        _characterId = string.IsNullOrWhiteSpace(characterId) ? "character" : characterId.Trim();
        _storyVersion = string.IsNullOrWhiteSpace(storyVersion) ? "v1" : storyVersion.Trim();
        _filePath = Path.GetFullPath(relationshipFilePath);
        _vocab = vocab ?? StateVocab.Default;

        CurrentState = RelationshipStore.LoadOrCreate(_filePath, _characterId, _storyVersion, _vocab);
        if (!string.Equals(CurrentState.StoryVersion, _storyVersion, StringComparison.Ordinal))
        {
            CurrentState = CurrentState with { StoryVersion = _storyVersion };
            SaveCurrentState();
        }
        else
        {
            _lastSavedJson = File.ReadAllText(_filePath, Encoding.UTF8);
        }

        _chat.State = CurrentState.FormatPromptState(_vocab);
    }

    public async IAsyncEnumerable<string> StreamTurnAsync(
        string userText,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await _turnLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            ReloadIfExternallyModified();

            JudgeOutcome judgeOutcome;
            if (EnableLlmJudge)
            {
                var history = _chat.GetRecentHistory(4);
                judgeOutcome = await _judge.JudgeAsync(CurrentState.CharacterId, CurrentState, history, userText, ct)
                    .ConfigureAwait(false);
            }
            else
            {
                var pre = RulePrescreen.Analyze(userText);
                judgeOutcome = new JudgeOutcome(false, pre.Engagement, pre.Delta, pre.Emotion, pre.Expression, pre.Note, pre.IsHostile);
            }

            CurrentState = CurrentState.ApplyTurn(
                judgeOutcome.Delta,
                judgeOutcome.Engagement,
                judgeOutcome.Emotion,
                judgeOutcome.Expression,
                judgeOutcome.Note,
                _vocab,
                isHostile: judgeOutcome.IsHostile,
                incrementTurn: true);

            SaveCurrentState();

            string promptState = CurrentState.FormatPromptState(_vocab);
            _chat.State = promptState;

            var snapshot = BuildSnapshot(CurrentState, promptState, judgeOutcome);
            StateUpdated?.Invoke(snapshot);

            string formattedUser = FormatUserInput(userText);
            var replyBuilder = new StringBuilder();
            await foreach (var piece in _chat.StreamAsync(formattedUser, ct).ConfigureAwait(false))
            {
                replyBuilder.Append(piece);
                yield return piece;
            }

            LastTurnResult = new TurnResult(
                Reply: replyBuilder.ToString().Trim(),
                Snapshot: snapshot,
                Timings: _chat.LastTimings,
                FinishReason: _chat.LastFinishReason);
        }
        finally
        {
            _turnLock.Release();
        }
    }

    public async Task<TurnResult> SendTurnAsync(string userText, CancellationToken ct = default)
    {
        var sb = new StringBuilder();
        await foreach (var piece in StreamTurnAsync(userText, ct).ConfigureAwait(false))
        {
            sb.Append(piece);
        }
        return LastTurnResult!;
    }

    /// <summary>선물, 미니게임, 스토리 이벤트 등 대화 외 게임 시스템에서 즉시 스탯·감정을 갱신할 때 사용한다.</summary>
    public async Task<TurnStateSnapshot> ApplyExternalEventAsync(
        RelationshipDelta delta,
        int engagement = 0,
        string? emotion = null,
        string? expression = null,
        string? note = null,
        CancellationToken ct = default)
    {
        await _turnLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            ReloadIfExternallyModified();
            CurrentState = CurrentState.ApplyTurn(
                delta,
                engagement,
                emotion,
                expression,
                note,
                _vocab,
                isHostile: false,
                incrementTurn: false);
            SaveCurrentState();

            string promptState = CurrentState.FormatPromptState(_vocab);
            _chat.State = promptState;
            var snapshot = BuildSnapshot(CurrentState, promptState, null);
            StateUpdated?.Invoke(snapshot);
            return snapshot;
        }
        finally
        {
            _turnLock.Release();
        }
    }

    public async Task<TurnStateSnapshot> SetStoryVersionAsync(
        string storyVersion,
        int? loraId = null,
        CancellationToken ct = default)
    {
        await _turnLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            ReloadIfExternallyModified();
            _storyVersion = string.IsNullOrWhiteSpace(storyVersion) ? _storyVersion : storyVersion.Trim();
            CurrentState = CurrentState with { StoryVersion = _storyVersion, UpdatedAtUtc = DateTimeOffset.UtcNow };
            _chat.LoraId = loraId;
            SaveCurrentState();

            string promptState = CurrentState.FormatPromptState(_vocab);
            _chat.State = promptState;
            var snapshot = BuildSnapshot(CurrentState, promptState, null);
            StateUpdated?.Invoke(snapshot);
            return snapshot;
        }
        finally
        {
            _turnLock.Release();
        }
    }

    void ReloadIfExternallyModified()
    {
        if (!File.Exists(_filePath)) return;
        var diskRaw = File.ReadAllText(_filePath, Encoding.UTF8);
        if (string.Equals(diskRaw, _lastSavedJson, StringComparison.Ordinal)) return;

        var obj = JsonNode.Parse(diskRaw)?.AsObject()
            ?? throw new InvalidDataException($"외부 수정된 관계 JSON 형식이 잘못됨: {_filePath}");
        CurrentState = RelationshipState.FromJson(obj, _characterId, _storyVersion, _vocab);
        _storyVersion = CurrentState.StoryVersion;
        _lastSavedJson = diskRaw;
    }

    void SaveCurrentState()
    {
        RelationshipStore.SaveAtomic(_filePath, CurrentState, _vocab);
        _lastSavedJson = File.ReadAllText(_filePath, Encoding.UTF8);
    }

    string FormatUserInput(string userText)
    {
        if (!PrefixPlayerSpeaker) return userText;
        var trimmed = userText.TrimStart();
        if (trimmed.StartsWith("플레이어:", StringComparison.Ordinal)
            || trimmed.StartsWith("[지문]", StringComparison.Ordinal)
            || trimmed.StartsWith("[장면]", StringComparison.Ordinal))
        {
            return userText;
        }
        return $"플레이어: {userText}";
    }

    TurnStateSnapshot BuildSnapshot(RelationshipState state, string promptState, JudgeOutcome? judge) => new(
        State: state,
        Stage: state.GetStage(_vocab),
        Expression: _vocab.NormalizeExpression(state.Expression),
        PromptState: promptState,
        Judge: judge);

    public void Dispose() => _turnLock.Dispose();
}
