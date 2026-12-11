using System;
using System.Collections.Generic;
using System.Net.Http;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace ExaChat;

/// <summary>Pre-Reply 판정 결과. Category = state_vocab.json reactions 의 key (판정 정보가 없으면 null = 상태 유지).</summary>
public sealed record JudgeOutcome(
    bool LlmUsed,
    string? Category,
    int Engagement,
    RelationshipDelta Delta,
    string? Emotion,
    string? Expression,
    string Note,
    bool IsHostile,
    string? Error = null);

/// <summary>
/// 답변 생성 직전(Pre-Reply) 유저 발화 판정기.
/// LLM 은 발화 유형(reactions)과 감정·표정만 고르고, 스탯 변화량은 반응표가 정한다.
/// (Kanana-2-3B 에 7축 수치를 직접 내게 하면 모든 발화에 engagement=-3·델타 0·평온/neutral 만 나옴 — 2026-12-11 실측.
///  유형 분류 + 소수 예시로 바꾸면 칭찬·선물·사과·호감·위로를 구분하고 판정 시간도 약 1.4초 → 0.15초.)
/// 0ms 규칙(reactions[].pattern)은 아첨 편향 방지용: 규칙이 LLM 보다 더 부정적일 때만 이긴다 (욕설인데 LLM 이 칭찬).
/// 긍정 규칙은 LLM 을 뒤집지 않는다 — "너 하나도 안 좋아해"·"미안하다고 하면 다야?" 는 LLM 이 맞게 부정으로 분류함 (2026-12-11 리뷰 실측).
/// 그래서 부정 pattern 은 오탐이 거의 없는 직접적 욕설·명령만 둔다 ("배고파 죽어"·"내가 바보였어, 미안해" 는 LLM 이 판단).
/// 실패/타임아웃/잘못된 JSON 이면 규칙 결과(없으면 변화 없음)로 폴백해 대화를 멈추지 않는다.
/// </summary>
public sealed class PreTurnJudge
{
    static readonly Regex ThinkBlockRegex = new(@"<think>[\s\S]*?</think>", RegexOptions.IgnoreCase | RegexOptions.Compiled);
    static readonly Regex UnclosedThinkRegex = new(@"<think>[\s\S]*$", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    readonly HttpClient _http;
    readonly StateVocab _vocab;
    readonly HashSet<string> _negativeEmotions = new(StringComparer.Ordinal);
    readonly HashSet<string> _negativeExpressions = new(StringComparer.OrdinalIgnoreCase);

    public TimeSpan Timeout { get; init; } = TimeSpan.FromSeconds(5);
    public int MaxTokens { get; init; } = 48;
    /// <summary>판정 프롬프트에 넣을 직전 대화 쌍 수 (짧은 대답 "응" 등의 맥락용).</summary>
    public int HistoryPairs { get; init; } = 2;
    /// <summary>다중 LoRA 서버에서 판정에 적용할 어댑터 ID (기본 null = 요청에 lora 생략 → 서버 기본 배율, 보통 베이스 모델).</summary>
    public int? LoraId { get; set; }
    public double LoraScale { get; set; } = 0.0;

    public PreTurnJudge(HttpClient http, StateVocab vocab)
    {
        _http = http;
        _vocab = vocab;
        // 부정 반응이 쓰는 감정·표정만 "부정"으로 봄 (반응표에서 파생 → 어휘를 바꿔도 따라감)
        foreach (var r in vocab.Reactions)
        {
            if (r.Engagement >= 0) continue;
            _negativeEmotions.Add(r.Emotion);
            _negativeExpressions.Add(r.Expression);
        }
    }

    /// <summary>0ms 규칙: pattern 이 맞는 반응 중 engagement 가 가장 낮은 것 (부정 우선 — "미안한데 꺼져" = 적대).</summary>
    public ReactionDefinition? Prescreen(string userText)
    {
        if (string.IsNullOrWhiteSpace(userText)) return null;
        ReactionDefinition? best = null;
        foreach (var r in _vocab.Reactions)
            if (r.Matches(userText) && (best is null || r.Engagement < best.Engagement)) best = r;
        return best;
    }

    /// <summary>LLM 없이 규칙만으로 판정 (EmoteChatSession.EnableLlmJudge=false).</summary>
    public JudgeOutcome RuleOnly(string userText) => Fallback(Prescreen(userText), null);

    public async Task<JudgeOutcome> JudgeAsync(
        string characterName,
        IReadOnlyList<(string Role, string Content)> recentHistory,
        string userText,
        CancellationToken ct = default)
    {
        var rule = Prescreen(userText);
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(Timeout);
        try
        {
            using var req = BuildJudgeRequest(characterName, recentHistory, userText);
            using var res = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
            if (!res.IsSuccessStatusCode)
                return Fallback(rule, $"HTTP {(int)res.StatusCode}");

            var root = JsonNode.Parse(await res.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false)) as JsonObject;
            var content = root?["choices"]?[0]?["message"]?["content"] is JsonValue cv && cv.TryGetValue<string>(out var c) ? c : null;
            if (string.IsNullOrWhiteSpace(content))
                return Fallback(rule, "empty_judge_response");

            var parsed = Parse(content);
            return parsed is null ? Fallback(rule, "invalid_judge_json") : Decide(rule, parsed.Value.Reaction, parsed.Value.Emotion, parsed.Value.Expression);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (OperationCanceledException)
        {
            return Fallback(rule, "judge_timeout");
        }
        catch (Exception ex)  // 판정은 부가 기능: 어떤 실패도 대화를 멈추지 않음 (설계 금지선)
        {
            return Fallback(rule, ex.Message);
        }
    }

    internal HttpRequestMessage BuildJudgeRequest(
        string characterName,
        IReadOnlyList<(string Role, string Content)> recentHistory,
        string userText)
    {
        var cats = new JsonArray();
        var sys = new StringBuilder(
            $"너는 대화 분류기다. 플레이어가 캐릭터 '{characterName}'에게 방금 한 말을 아래 분류 중 하나로 고르고, " +
            $"그 말을 들은 {characterName}의 감정과 표정을 고른다. JSON 한 줄만 출력한다.\n분류: ");
        for (int i = 0; i < _vocab.Reactions.Count; i++)
        {
            var r = _vocab.Reactions[i];
            cats.Add(r.Key);
            sys.Append(i == 0 ? "" : " / ").Append(r.Key).Append('=').Append(r.Description);
        }
        var emotions = new JsonArray();
        foreach (var e in _vocab.Emotions) emotions.Add(e);
        var expressions = new JsonArray();
        foreach (var x in _vocab.Expressions) expressions.Add(x.Key);

        var messages = new JsonArray { Msg("system", sys.ToString()) };
        foreach (var r in _vocab.Reactions)  // 소수 예시: 반응표의 example → 그 반응의 기본 감정·표정
        {
            if (string.IsNullOrWhiteSpace(r.Example)) continue;
            messages.Add(Msg("user", $"플레이어: {r.Example}"));
            messages.Add(Msg("assistant", Answer(r.Key, r.Emotion, r.Expression)));
        }

        var last = new StringBuilder();
        int start = Math.Max(0, recentHistory.Count - HistoryPairs * 2);
        if (start < recentHistory.Count)
        {
            last.AppendLine("(앞선 대화)");
            for (int i = start; i < recentHistory.Count; i++)
            {
                var (role, text) = recentHistory[i];
                // history 의 user 턴은 이미 "플레이어: …" 형식 (EmoteChatSession 이 붙임)
                last.AppendLine(role == "assistant" ? $"{characterName}: {text}" : text);
            }
            last.AppendLine("(분류할 말)");
        }
        last.Append("플레이어: ").Append(userText.Trim());
        messages.Add(Msg("user", last.ToString()));

        var body = new JsonObject
        {
            ["messages"] = messages,
            ["stream"] = false,
            // 고정 앞부분(system + 예시)을 서버 프롬프트 캐시에서 재사용. 단일 슬롯(-np 1)이어도 메인 대화 상태는
            // llama-server 의 --cache-ram(기본 8192MiB) 에 저장됐다가 다음 본 응답 때 복원됨 (--emotelive 의 캐시 재사용 수로 확인)
            ["cache_prompt"] = true,
            ["temperature"] = 0,
            ["max_tokens"] = MaxTokens,
            ["response_format"] = new JsonObject
            {
                ["type"] = "json_schema",
                ["json_schema"] = new JsonObject
                {
                    ["name"] = "turn_judge",
                    ["strict"] = true,
                    ["schema"] = new JsonObject
                    {
                        ["type"] = "object",
                        ["additionalProperties"] = false,
                        ["required"] = new JsonArray("category", "emotion", "expression"),
                        ["properties"] = new JsonObject
                        {
                            ["category"] = new JsonObject { ["type"] = "string", ["enum"] = cats },
                            ["emotion"] = new JsonObject { ["type"] = "string", ["enum"] = emotions },
                            ["expression"] = new JsonObject { ["type"] = "string", ["enum"] = expressions },
                        },
                    },
                },
            },
        };
        if (LoraId is int loraId)
            body["lora"] = new JsonArray(new JsonObject { ["id"] = loraId, ["scale"] = LoraScale });

        return new HttpRequestMessage(HttpMethod.Post, "v1/chat/completions")
        {
            Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"),
        };
    }

    /// <summary>판정 JSON → (반응, 감정, 표정). 분류가 반응표에 없거나 JSON 이 아니면 null.</summary>
    internal (ReactionDefinition Reaction, string Emotion, string Expression)? Parse(string rawContent)
    {
        var cleaned = UnclosedThinkRegex.Replace(ThinkBlockRegex.Replace(rawContent, ""), "");
        int first = cleaned.IndexOf('{'), last = cleaned.LastIndexOf('}');
        if (first < 0 || last <= first) return null;
        JsonObject? obj;
        try { obj = JsonNode.Parse(cleaned[first..(last + 1)]) as JsonObject; }
        catch (System.Text.Json.JsonException) { return null; }
        if (obj is null) return null;

        static string? Str(JsonObject o, string key) => o[key] is JsonValue v && v.TryGetValue<string>(out var s) ? s : null;
        var reaction = _vocab.FindReaction(Str(obj, "category"));
        if (reaction is null) return null;
        return (reaction, _vocab.NormalizeEmotion(Str(obj, "emotion")), _vocab.NormalizeExpression(Str(obj, "expression")).Key);
    }

    /// <summary>규칙 신호와 LLM 판정을 합친다. 변화량은 항상 반응표에서.</summary>
    internal JudgeOutcome Decide(ReactionDefinition? rule, ReactionDefinition llm, string llmEmotion, string llmExpression)
    {
        bool ruleWins = rule is not null && rule.Engagement < 0 && rule.Engagement < llm.Engagement;
        var r = ruleWins ? rule! : llm;
        string emotion = ruleWins ? r.Emotion : llmEmotion;
        string expression = ruleWins ? r.Expression : llmExpression;
        // 기본값(평온/neutral) = LLM 이 고르지 못한 것 → 반응의 기본 감정·표정 (예: 선물인데 평온/neutral)
        if (emotion == _vocab.DefaultEmotion) emotion = r.Emotion;
        if (expression == _vocab.DefaultExpression) expression = r.Expression;
        // 부정 반응에 긍정 감정·표정이 붙는 아첨 편향 차단
        if (r.Engagement < 0)
        {
            if (!_negativeEmotions.Contains(emotion)) emotion = r.Emotion;
            if (!_negativeExpressions.Contains(expression)) expression = r.Expression;
        }
        return new JudgeOutcome(true, r.Key, r.Engagement, r.Delta, emotion, expression,
            ruleWins ? $"{r.Key} (규칙)" : r.Key, IsHostile(r));
    }

    JudgeOutcome Fallback(ReactionDefinition? rule, string? error) => rule is null
        ? new JudgeOutcome(false, null, 0, RelationshipDelta.Zero, null, null, "", false, error)
        : new JudgeOutcome(false, rule.Key, rule.Engagement, rule.Delta, rule.Emotion, rule.Expression, $"{rule.Key} (규칙)", IsHostile(rule), error);

    static bool IsHostile(ReactionDefinition r) => r.Engagement <= -3;

    static readonly System.Text.Json.JsonSerializerOptions Utf8Json =
        new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    static string Answer(string category, string emotion, string expression) =>
        new JsonObject { ["category"] = category, ["emotion"] = emotion, ["expression"] = expression }.ToJsonString(Utf8Json);

    static JsonObject Msg(string role, string content) => new() { ["role"] = role, ["content"] = content };
}
