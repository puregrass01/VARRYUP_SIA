using System;
using System.Collections.Generic;
using System.Net.Http;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace ExaChat;

public sealed record PrescreenResult(
    bool Matched,
    bool IsHostile,
    RelationshipDelta Delta,
    int Engagement,
    string? Emotion,
    string? Expression,
    string Note);

/// <summary>
/// LLM 호출 전 0ms 규칙 프리스크린.
/// 명백한 적대/모욕은 LLM 이 유화적으로 평가하더라도 최소 긴장 하한(hostility floor)을 강제한다.
/// </summary>
public static class RulePrescreen
{
    static readonly Regex HostileRegex = new(
        @"(꺼져|닥쳐|귀찮게\s*굴지\s*마|짜증\s*나|진짜\s*싫어|죽어|최악이야|역겨워|바보|멍청|시발|씨발|병신|\bfuck\s*(?:you|off)\b|\bshut\s*up\b|\bhate\s*you\b|\bidiot\b|\bworthless\b)",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    static readonly Regex ApologyRegex = new(
        @"(미안|죄송|잘못했|화\s*풀어|\bsorry\b|\bapologize\b)",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    static readonly Regex WarmRegex = new(
        @"(선물|고마워|고맙|잘했어|최고|멋져|귀여워|좋아해|사랑해|감사해)",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    public static PrescreenResult Analyze(string userText)
    {
        if (string.IsNullOrWhiteSpace(userText))
            return new PrescreenResult(false, false, RelationshipDelta.Zero, 0, null, null, "");

        if (HostileRegex.IsMatch(userText))
        {
            return new PrescreenResult(
                Matched: true,
                IsHostile: true,
                Delta: new RelationshipDelta(Affection: -2, Comfort: -3, Respect: -3, Tension: 6),
                Engagement: -3,
                Emotion: "화남",
                Expression: "angry",
                Note: "적대적 표현 감지");
        }

        if (ApologyRegex.IsMatch(userText))
        {
            return new PrescreenResult(
                Matched: true,
                IsHostile: false,
                Delta: new RelationshipDelta(Comfort: 1, Respect: 1, Tension: -3),
                Engagement: 1,
                Emotion: "평온",
                Expression: "shy",
                Note: "사과 표현 감지");
        }

        if (WarmRegex.IsMatch(userText))
        {
            return new PrescreenResult(
                Matched: true,
                IsHostile: false,
                Delta: new RelationshipDelta(Affection: 2, Chemistry: 1, Comfort: 1, Tension: -1),
                Engagement: 2,
                Emotion: "기쁨",
                Expression: "smile",
                Note: "호의/칭찬/선물 표현 감지");
        }

        return new PrescreenResult(false, false, RelationshipDelta.Zero, 0, null, null, "");
    }
}

public sealed record JudgeOutcome(
    bool LlmUsed,
    int Engagement,
    RelationshipDelta Delta,
    string? Emotion,
    string? Expression,
    string Note,
    bool IsHostile,
    string? Error = null);

/// <summary>
/// 답변 생성 직전(Pre-Reply) 유저 발화의 뉘앙스를 구조화 JSON Schema 로 판정한다.
/// cache_prompt=false 로 메인 대화의 KV 캐시를 밀어내지 않으며, 실패/타임아웃 시 0ms 규칙 결과로 안전 폴백한다.
/// </summary>
public sealed class PreTurnJudge
{
    static readonly Regex ThinkBlockRegex = new(@"<think>[\s\S]*?</think>", RegexOptions.IgnoreCase | RegexOptions.Compiled);
    static readonly Regex UnclosedThinkRegex = new(@"<think>[\s\S]*$", RegexOptions.IgnoreCase | RegexOptions.Compiled);
    static readonly Regex CodeFenceRegex = new(@"^```(?:json)?\s*|\s*```$", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    readonly HttpClient _http;
    readonly StateVocab _vocab;

    public TimeSpan Timeout { get; init; } = TimeSpan.FromSeconds(5);
    public int MaxTokens { get; init; } = 128;
    /// <summary>Tier 2 다중 LoRA 서버에서 판정 시 적용할 어댑터 ID (기본 null; 설정 시 scale=0 으로 베이스 모델 판정).</summary>
    public int? LoraId { get; set; }
    public double LoraScale { get; set; } = 0.0;

    public PreTurnJudge(HttpClient http, StateVocab vocab)
    {
        _http = http;
        _vocab = vocab;
    }

    public async Task<JudgeOutcome> JudgeAsync(
        string characterName,
        RelationshipState currentState,
        IReadOnlyList<(string Role, string Content)> recentHistory,
        string userText,
        CancellationToken ct = default)
    {
        var prescreen = RulePrescreen.Analyze(userText);
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(Timeout);

        try
        {
            using var req = BuildJudgeRequest(characterName, currentState, recentHistory, userText);
            using var res = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
            if (!res.IsSuccessStatusCode)
                return Fallback(prescreen, $"HTTP {(int)res.StatusCode}");

            var bodyStr = await res.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
            var root = JsonNode.Parse(bodyStr)?.AsObject();
            var content = root?["choices"]?[0]?["message"]?["content"]?.GetValue<string>()
                       ?? root?["choices"]?[0]?["text"]?.GetValue<string>()
                       ?? root?["content"]?.GetValue<string>();

            if (string.IsNullOrWhiteSpace(content))
                return Fallback(prescreen, "empty_judge_response");

            var parsed = TryParseJudgeContent(content, _vocab, prescreen);
            return parsed ?? Fallback(prescreen, "invalid_judge_json");
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (OperationCanceledException)
        {
            return Fallback(prescreen, "judge_timeout");
        }
        catch (Exception ex)
        {
            return Fallback(prescreen, ex.Message);
        }
    }

    internal HttpRequestMessage BuildJudgeRequest(
        string characterName,
        RelationshipState currentState,
        IReadOnlyList<(string Role, string Content)> recentHistory,
        string userText)
    {
        var stage = currentState.GetStage(_vocab);
        var emoEnum = new JsonArray();
        foreach (var e in _vocab.Emotions) emoEnum.Add(e);
        var exprEnum = new JsonArray();
        foreach (var ex in _vocab.Expressions) exprEnum.Add(ex.Key);

        int maxD = _vocab.MaxEvalDelta;
        int maxT = _vocab.MaxTensionDelta;

        var schema = new JsonObject
        {
            ["type"] = "object",
            ["additionalProperties"] = false,
            ["required"] = new JsonArray(
                "engagement", "affectionDelta", "trustDelta", "chemistryDelta",
                "comfortDelta", "respectDelta", "curiosityDelta", "tensionDelta",
                "emotion", "expression", "note"),
            ["properties"] = new JsonObject
            {
                ["engagement"] = new JsonObject { ["type"] = "integer", ["minimum"] = -3, ["maximum"] = 3 },
                ["affectionDelta"] = new JsonObject { ["type"] = "integer", ["minimum"] = -maxD, ["maximum"] = maxD },
                ["trustDelta"] = new JsonObject { ["type"] = "integer", ["minimum"] = -maxD, ["maximum"] = maxD },
                ["chemistryDelta"] = new JsonObject { ["type"] = "integer", ["minimum"] = -maxD, ["maximum"] = maxD },
                ["comfortDelta"] = new JsonObject { ["type"] = "integer", ["minimum"] = -maxD, ["maximum"] = maxD },
                ["respectDelta"] = new JsonObject { ["type"] = "integer", ["minimum"] = -maxD, ["maximum"] = maxD },
                ["curiosityDelta"] = new JsonObject { ["type"] = "integer", ["minimum"] = -maxD, ["maximum"] = maxD },
                ["tensionDelta"] = new JsonObject { ["type"] = "integer", ["minimum"] = -maxD, ["maximum"] = maxT },
                ["emotion"] = new JsonObject { ["type"] = "string", ["enum"] = emoEnum },
                ["expression"] = new JsonObject { ["type"] = "string", ["enum"] = exprEnum },
                ["note"] = new JsonObject { ["type"] = "string" },
            },
        };

        var histSb = new StringBuilder();
        foreach (var (role, content) in recentHistory)
        {
            var who = role == "assistant" ? characterName : "플레이어";
            histSb.AppendLine($"{who}: {content}");
        }

        var sysMsg =
            $"너는 캐릭터 '{characterName}'의 현재 내면 상태와 감정·관계 변화를 판정하는 평가기다. " +
            $"오직 JSON 스키마만 출력하고 대사나 설명을 덧붙이지 마라. " +
            $"친절·공감·유머는 호감/신뢰/편안함을 조금 올리고(+1~+3), 무례·적대·무시는 긴장(tensionDelta)을 크게 올리며(+3~+6) 호감/신뢰/편안함을 깎는다.";

        var usrMsg =
            $"현재 상태: 관계={stage.Label}, 감정={currentState.Emotion}, 표정={currentState.Expression}, " +
            $"긴장높음={currentState.Stats.Tension >= _vocab.TensionHighThreshold}, 위기={currentState.Flags.OnTheRocks}, 결별={currentState.Flags.BrokenUp}\n" +
            (histSb.Length > 0 ? $"최근 대화:\n{histSb}\n" : "") +
            $"방금 플레이어 발화: {userText}\n" +
            $"위 발화가 캐릭터에게 준 즉각적인 감정, 표정, 스탯 변화(engagement -3..+3)를 JSON으로 판정하라.";

        var body = new JsonObject
        {
            ["messages"] = new JsonArray
            {
                new JsonObject { ["role"] = "system", ["content"] = sysMsg },
                new JsonObject { ["role"] = "user", ["content"] = usrMsg },
            },
            ["stream"] = false,
            ["cache_prompt"] = false,
            ["temperature"] = 0,
            ["max_tokens"] = MaxTokens,
            ["response_format"] = new JsonObject
            {
                ["type"] = "json_schema",
                ["json_schema"] = new JsonObject
                {
                    ["name"] = "turn_judge",
                    ["strict"] = true,
                    ["schema"] = schema,
                },
            },
        };

        if (LoraId is int loraId)
        {
            body["lora"] = new JsonArray(new JsonObject { ["id"] = loraId, ["scale"] = LoraScale });
        }

        return new HttpRequestMessage(HttpMethod.Post, "v1/chat/completions")
        {
            Content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json"),
        };
    }

    internal static JudgeOutcome? TryParseJudgeContent(string rawContent, StateVocab vocab, PrescreenResult prescreen)
    {
        if (string.IsNullOrWhiteSpace(rawContent)) return null;

        var cleaned = ThinkBlockRegex.Replace(rawContent, "");
        cleaned = UnclosedThinkRegex.Replace(cleaned, "").Trim();
        cleaned = CodeFenceRegex.Replace(cleaned, "").Trim();

        int firstBrace = cleaned.IndexOf('{');
        int lastBrace = cleaned.LastIndexOf('}');
        if (firstBrace < 0 || lastBrace <= firstBrace) return null;
        var jsonSlice = cleaned.Substring(firstBrace, lastBrace - firstBrace + 1);

        JsonObject? obj;
        try
        {
            obj = JsonNode.Parse(jsonSlice)?.AsObject();
        }
        catch
        {
            return null;
        }
        if (obj is null) return null;

        static int IntField(JsonObject o, string key, int fallback = 0)
        {
            if (o[key] is not JsonValue v) return fallback;
            if (v.TryGetValue<int>(out var i)) return i;
            if (v.TryGetValue<double>(out var d)) return (int)Math.Round(d);
            return fallback;
        }

        int engagement = Math.Clamp(IntField(obj, "engagement"), -3, 3);
        int aff = IntField(obj, "affectionDelta");
        int tru = IntField(obj, "trustDelta");
        int che = IntField(obj, "chemistryDelta");
        int com = IntField(obj, "comfortDelta");
        int res = IntField(obj, "respectDelta");
        int cur = IntField(obj, "curiosityDelta");
        int ten = IntField(obj, "tensionDelta");

        var rawEmotion = obj["emotion"] is JsonValue ev && ev.TryGetValue<string>(out var es) ? es : null;
        var rawExpr = obj["expression"] is JsonValue xv && xv.TryGetValue<string>(out var xs) ? xs : null;
        var note = obj["note"] is JsonValue nv && nv.TryGetValue<string>(out var ns) ? ns.Trim() : "";

        string emotion = vocab.NormalizeEmotion(rawEmotion);
        string expression = vocab.NormalizeExpression(rawExpr).Key;

        // 3B 모델의 과도한 아첨 편향을 막기 위해, 규칙 프리스크린이 적대 발화를 잡았으면 최소 페널티 하한을 강제한다.
        if (prescreen.IsHostile)
        {
            engagement = Math.Min(engagement, -2);
            aff = Math.Min(aff, -1);
            com = Math.Min(com, -2);
            res = Math.Min(res, -2);
            ten = Math.Max(ten, 4);
            if (emotion is "평온" or "기쁨" or "설렘" or "고마움" or "호기심")
                emotion = "화남";
            if (expression is "neutral" or "smile" or "blush" or "excited" or "shy")
                expression = "angry";
            if (string.IsNullOrEmpty(note))
                note = prescreen.Note;
        }

        var delta = new RelationshipDelta(aff, tru, che, com, res, cur, ten)
            .Clamp(vocab.MaxEvalDelta, vocab.MaxTensionDelta);

        return new JudgeOutcome(
            LlmUsed: true,
            Engagement: engagement,
            Delta: delta,
            Emotion: emotion,
            Expression: expression,
            Note: note,
            IsHostile: prescreen.IsHostile);
    }

    static JudgeOutcome Fallback(PrescreenResult prescreen, string error) => new(
        LlmUsed: false,
        Engagement: prescreen.Engagement,
        Delta: prescreen.Delta,
        Emotion: prescreen.Emotion,
        Expression: prescreen.Expression,
        Note: prescreen.Note,
        IsHostile: prescreen.IsHostile,
        Error: error);
}
