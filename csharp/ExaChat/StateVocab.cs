using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json.Nodes;

namespace ExaChat;

public sealed record StageDefinition(string Key, double MinWarmth, string Label, string SpeechTone);

public sealed record ExpressionDefinition(string Key, string Label);

/// <summary>
/// 발화 유형 1개: Pre-Reply 판정기(LLM)는 유형만 고르고, 스탯 변화량·기본 감정/표정은 이 표가 정한다.
/// Example 은 판정기 소수 예시(few-shot), Pattern 은 0ms 규칙 프리스크린 정규식(없으면 LLM 전용).
/// </summary>
public sealed record ReactionDefinition(
    string Key, string Description, string Example, int Engagement,
    RelationshipDelta Delta, string Emotion, string Expression, string? Pattern)
{
    // 정적 Regex.IsMatch 는 패턴을 내부 캐시(Regex.CacheSize 기본 15)에 두므로 반응 수가 그 이하면 매 턴 재컴파일 없음
    public bool Matches(string text) => Pattern is { Length: > 0 } p
        && System.Text.RegularExpressions.Regex.IsMatch(text, p, System.Text.RegularExpressions.RegexOptions.IgnoreCase);
}

/// <summary>
/// Python(moe/format/state_vocab.json)과 C# 런타임이 공유하는 관계 단계·감정·표정 닫힌 어휘 및 임계치.
/// 파일이 없으면 내장 기본값(<see cref="Default"/>)으로 동작한다.
/// </summary>
public sealed class StateVocab
{
    public int SchemaVersion { get; }
    public int StatMin { get; }
    public int StatMax { get; }
    public int MaxEvalDelta { get; }
    public int MaxTensionDelta { get; }
    public int TensionHighThreshold { get; }
    public string TensionToneHint { get; }
    public string OffendedToneHint { get; }
    public string OnTheRocksToneHint { get; }
    public string BrokenUpToneHint { get; }
    public double OnTheRocksWarmthFloor { get; }
    public int OnTheRocksTensionCeil { get; }
    public int BreakupHardMargin { get; }
    public int BreakupScarStep { get; }
    public int BreakupScarMax { get; }
    public double ReconcileWarmth { get; }
    public int ReconcileMaxTension { get; }
    public double AttachedWarmthThreshold { get; }
    public IReadOnlyList<StageDefinition> Stages { get; }
    public IReadOnlyDictionary<string, string> VersionDefaultStage { get; }
    public IReadOnlyList<string> Emotions { get; }
    public string DefaultEmotion { get; }
    public IReadOnlyList<ExpressionDefinition> Expressions { get; }
    public string DefaultExpression { get; }
    public IReadOnlyList<ReactionDefinition> Reactions { get; }

    readonly HashSet<string> _emotionSet;
    readonly Dictionary<string, ExpressionDefinition> _exprByKey;
    readonly Dictionary<string, ExpressionDefinition> _exprByLabel;

    public static StateVocab Default { get; } = CreateDefault();

    StateVocab(
        int schemaVersion,
        int statMin,
        int statMax,
        int maxEvalDelta,
        int maxTensionDelta,
        int tensionHighThreshold,
        string tensionToneHint,
        string offendedToneHint,
        string onTheRocksToneHint,
        string brokenUpToneHint,
        double onTheRocksWarmthFloor,
        int onTheRocksTensionCeil,
        int breakupHardMargin,
        int breakupScarStep,
        int breakupScarMax,
        double reconcileWarmth,
        int reconcileMaxTension,
        double attachedWarmthThreshold,
        IReadOnlyList<StageDefinition> stages,
        IReadOnlyDictionary<string, string> versionDefaultStage,
        IReadOnlyList<string> emotions,
        string defaultEmotion,
        IReadOnlyList<ExpressionDefinition> expressions,
        string defaultExpression,
        IReadOnlyList<ReactionDefinition> reactions)
    {
        if (stages.Count == 0) throw new ArgumentException("stages cannot be empty");
        if (reactions.Count == 0) throw new ArgumentException("reactions cannot be empty");
        if (emotions.Count == 0) throw new ArgumentException("emotions cannot be empty");
        if (expressions.Count == 0) throw new ArgumentException("expressions cannot be empty");

        var sortedStages = new List<StageDefinition>(stages);
        sortedStages.Sort((a, b) => a.MinWarmth.CompareTo(b.MinWarmth));

        SchemaVersion = schemaVersion;
        StatMin = statMin;
        StatMax = statMax;
        MaxEvalDelta = maxEvalDelta;
        MaxTensionDelta = maxTensionDelta;
        TensionHighThreshold = tensionHighThreshold;
        TensionToneHint = tensionToneHint;
        OffendedToneHint = offendedToneHint;
        OnTheRocksToneHint = onTheRocksToneHint;
        BrokenUpToneHint = brokenUpToneHint;
        OnTheRocksWarmthFloor = onTheRocksWarmthFloor;
        OnTheRocksTensionCeil = onTheRocksTensionCeil;
        BreakupHardMargin = breakupHardMargin;
        BreakupScarStep = breakupScarStep;
        BreakupScarMax = breakupScarMax;
        ReconcileWarmth = reconcileWarmth;
        ReconcileMaxTension = reconcileMaxTension;
        AttachedWarmthThreshold = attachedWarmthThreshold;
        Stages = sortedStages;
        VersionDefaultStage = versionDefaultStage;
        Emotions = emotions;
        _emotionSet = new HashSet<string>(emotions, StringComparer.Ordinal);
        DefaultEmotion = _emotionSet.Contains(defaultEmotion) ? defaultEmotion : emotions[0];
        Expressions = expressions;
        _exprByKey = new Dictionary<string, ExpressionDefinition>(StringComparer.OrdinalIgnoreCase);
        _exprByLabel = new Dictionary<string, ExpressionDefinition>(StringComparer.Ordinal);
        foreach (var e in expressions)
        {
            _exprByKey[e.Key] = e;
            _exprByLabel[e.Label] = e;
        }
        DefaultExpression = _exprByKey.ContainsKey(defaultExpression) ? _exprByKey[defaultExpression].Key : expressions[0].Key;
        // 반응표의 감정·표정도 닫힌 어휘로 맞춤 (편집 오타가 JSON 에 새 값으로 저장되지 않게)
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var normalized = new List<ReactionDefinition>(reactions.Count);
        foreach (var r in reactions)
        {
            if (!seen.Add(r.Key)) throw new ArgumentException($"reactions key 중복: {r.Key}");
            normalized.Add(r with { Emotion = NormalizeEmotion(r.Emotion), Expression = NormalizeExpression(r.Expression).Key });
        }
        Reactions = normalized;
    }

    static StateVocab CreateDefault() => new(
        schemaVersion: 1,
        statMin: 0,
        statMax: 100,
        maxEvalDelta: 4,
        maxTensionDelta: 6,
        tensionHighThreshold: 60,
        tensionToneHint: "지금은 긴장·불편함이 있어 차갑고 짧게 반응",
        offendedToneHint: "상처받거나 화가 남아 있어 거리감을 두고 반응",
        onTheRocksToneHint: "관계가 위태로워 경계심과 서운함이 배어남",
        brokenUpToneHint: "관계가 깨진 뒤라 냉담하고 선을 긋는 태도",
        onTheRocksWarmthFloor: 25,
        onTheRocksTensionCeil: 75,
        breakupHardMargin: 12,
        breakupScarStep: 5,
        breakupScarMax: 15,
        reconcileWarmth: 50,
        reconcileMaxTension: 35,
        attachedWarmthThreshold: 45,
        stages: new StageDefinition[]
        {
            new("near-strangers", 0, "처음 만난 사이", "예의 바르고 조심스럽게, 거리감 유지"),
            new("acquaintances", 10, "아는 사이", "가볍고 친절하게, 아직은 선을 지킴"),
            new("warming-up", 25, "조금 친해짐", "편안하고 장난기 섞어, 호감을 드러내기 시작"),
            new("getting-close", 45, "가까운 사이", "친근하고 다정하게, 속마음을 조금씩 열음"),
            new("close", 65, "깊은 신뢰", "애정과 믿음이 묻어나게, 따뜻하고 솔직하게"),
            new("sweethearts", 82, "특별한 사이", "깊은 애정과 친밀함을 자연스럽게 표현"),
        },
        versionDefaultStage: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["v1"] = "near-strangers",
            ["v2"] = "warming-up",
            ["v3"] = "getting-close",
            ["v4"] = "close",
        },
        emotions: new[] { "평온", "기쁨", "설렘", "고마움", "호기심", "서운함", "화남", "경계", "걱정", "질투" },
        defaultEmotion: "평온",
        expressions: new ExpressionDefinition[]
        {
            new("neutral", "무표정"),
            new("smile", "미소"),
            new("blush", "수줍음"),
            new("excited", "신남"),
            new("shy", "부끄러움"),
            new("sad", "슬픔"),
            new("angry", "화남"),
            new("surprised", "놀람"),
        },
        defaultExpression: "neutral",
        reactions: new ReactionDefinition[]
        {
            new("일상", "평범한 인사·질문·잡담", "오늘 뭐 했어?", 0, new(Comfort: 1, Curiosity: 1), "평온", "neutral", null),
            new("칭찬", "능력·외모·행동을 칭찬", "너 정말 똑똑하다!", 2, new(Affection: 2, Chemistry: 1, Respect: 2), "기쁨", "smile",
                @"잘했|최고|멋져|대단|똑똑|귀여워|예뻐"),
            new("호감표현", "좋아한다·보고 싶다 등 애정 표현", "나 너랑 있으면 행복해", 2, new(Affection: 3, Chemistry: 2), "설렘", "blush",
                @"좋아해|사랑해|보고\s*싶"),
            new("선물", "무언가를 주거나 가져옴", "이거 너 주려고 사 왔어", 2, new(Affection: 2, Trust: 1, Comfort: 1), "고마움", "smile", @"선물"),
            new("위로", "걱정·공감·응원·감사, 고민을 털어놓음", "요즘 힘들지? 내가 도와줄게", 1, new(Trust: 2, Comfort: 2, Tension: -1), "고마움", "smile",
                @"고마워|고맙|감사해"),
            new("사과", "미안함을 표현", "미안, 내가 잘못했어", 1, new(Trust: 1, Comfort: 1, Tension: -4), "평온", "shy",
                @"미안|죄송|잘못했|화\s*풀어|\bsorry\b"),
            new("무시", "무관심·귀찮아함·냉담", "됐어, 관심 없어", -2, new(Affection: -1, Comfort: -2, Tension: 3), "서운함", "sad", null),
            new("적대", "욕설·모욕·위협", "바보야, 저리 가", -3, new(Affection: -2, Comfort: -3, Respect: -3, Tension: 6), "화남", "angry",
                @"닥쳐|(^|\s)꺼져\s*[!.~]*$|귀찮게\s*굴지\s*마|(^|\s)(너|넌|너는|니가|네가)\s*(진짜\s*|정말\s*)?(병신|멍청|쓸모\s*없)(?!.*(아니|않))\S*\s*[!.~]*$|\bfuck\s*(you|off)\b|\bshut\s*up\b"),
        });

    public static StateVocab LoadOrDefault(string? path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return Default;
        return LoadFromFile(path);
    }

    public static StateVocab LoadFromFile(string path)
    {
        var text = File.ReadAllText(path, Encoding.UTF8);
        var root = JsonNode.Parse(text)?.AsObject()
            ?? throw new InvalidDataException($"state_vocab JSON object expected: {path}");

        static int IntOr(JsonObject o, string key, int fallback) =>
            o[key] is JsonValue v && v.TryGetValue<int>(out var n) ? n : fallback;
        static double DoubleOr(JsonObject o, string key, double fallback) =>
            o[key] is JsonValue v && v.TryGetValue<double>(out var n) ? n : fallback;
        static string StrOr(JsonObject o, string key, string fallback) =>
            o[key] is JsonValue v && v.TryGetValue<string>(out var s) && !string.IsNullOrWhiteSpace(s) ? s : fallback;

        var d = Default;

        var stages = new List<StageDefinition>();
        if (root["stages"] is JsonArray stageArr)
        {
            foreach (var item in stageArr)
            {
                if (item is not JsonObject so) continue;
                var key = StrOr(so, "key", "");
                var minWarmth = DoubleOr(so, "minWarmth", 0);
                var label = StrOr(so, "label", "");
                var tone = StrOr(so, "speechTone", "");
                if (!string.IsNullOrEmpty(key) && !string.IsNullOrEmpty(label))
                    stages.Add(new StageDefinition(key, minWarmth, label, tone));
            }
        }
        if (stages.Count == 0) throw new InvalidDataException($"state_vocab missing stages: {path}");

        var verMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (root["versionDefaultStage"] is JsonObject vo)
        {
            foreach (var kv in vo)
            {
                if (kv.Value is JsonValue v && v.TryGetValue<string>(out var sv) && !string.IsNullOrWhiteSpace(sv))
                    verMap[kv.Key] = sv;
            }
        }

        var emotions = new List<string>();
        if (root["emotions"] is JsonArray emoArr)
        {
            foreach (var item in emoArr)
            {
                if (item is JsonValue v && v.TryGetValue<string>(out var es) && !string.IsNullOrWhiteSpace(es))
                    emotions.Add(es);
            }
        }
        if (emotions.Count == 0) throw new InvalidDataException($"state_vocab missing emotions: {path}");

        var expressions = new List<ExpressionDefinition>();
        if (root["expressions"] is JsonArray exprArr)
        {
            foreach (var item in exprArr)
            {
                if (item is not JsonObject eo) continue;
                var key = StrOr(eo, "key", "");
                var label = StrOr(eo, "label", "");
                if (!string.IsNullOrEmpty(key) && !string.IsNullOrEmpty(label))
                    expressions.Add(new ExpressionDefinition(key, label));
            }
        }
        if (expressions.Count == 0) throw new InvalidDataException($"state_vocab missing expressions: {path}");

        var reactions = new List<ReactionDefinition>();
        if (root["reactions"] is JsonArray reactArr)
        {
            foreach (var item in reactArr)
            {
                if (item is not JsonObject ro) continue;
                var key = StrOr(ro, "key", "");
                if (string.IsNullOrEmpty(key)) continue;
                var dl = ro["delta"] as JsonObject ?? new JsonObject();
                var pattern = ro["pattern"] is JsonValue pv && pv.TryGetValue<string>(out var ps) && !string.IsNullOrWhiteSpace(ps) ? ps : null;
                if (pattern is not null)
                {
                    try { _ = new System.Text.RegularExpressions.Regex(pattern); }
                    catch (ArgumentException ex) { throw new InvalidDataException($"state_vocab reactions[{key}].pattern 정규식 오류: {ex.Message}"); }
                }
                reactions.Add(new ReactionDefinition(
                    key, StrOr(ro, "description", key), StrOr(ro, "example", ""), Math.Clamp(IntOr(ro, "engagement", 0), -3, 3),
                    new RelationshipDelta(IntOr(dl, "affection", 0), IntOr(dl, "trust", 0), IntOr(dl, "chemistry", 0), IntOr(dl, "comfort", 0),
                        IntOr(dl, "respect", 0), IntOr(dl, "curiosity", 0), IntOr(dl, "tension", 0)),
                    StrOr(ro, "emotion", ""), StrOr(ro, "expression", ""), pattern));
            }
        }

        return new StateVocab(
            schemaVersion: IntOr(root, "schemaVersion", d.SchemaVersion),
            statMin: IntOr(root, "statMin", d.StatMin),
            statMax: IntOr(root, "statMax", d.StatMax),
            maxEvalDelta: IntOr(root, "maxEvalDelta", d.MaxEvalDelta),
            maxTensionDelta: IntOr(root, "maxTensionDelta", d.MaxTensionDelta),
            tensionHighThreshold: IntOr(root, "tensionHighThreshold", d.TensionHighThreshold),
            tensionToneHint: StrOr(root, "tensionToneHint", d.TensionToneHint),
            offendedToneHint: StrOr(root, "offendedToneHint", d.OffendedToneHint),
            onTheRocksToneHint: StrOr(root, "onTheRocksToneHint", d.OnTheRocksToneHint),
            brokenUpToneHint: StrOr(root, "brokenUpToneHint", d.BrokenUpToneHint),
            onTheRocksWarmthFloor: DoubleOr(root, "onTheRocksWarmthFloor", d.OnTheRocksWarmthFloor),
            onTheRocksTensionCeil: IntOr(root, "onTheRocksTensionCeil", d.OnTheRocksTensionCeil),
            breakupHardMargin: IntOr(root, "breakupHardMargin", d.BreakupHardMargin),
            breakupScarStep: IntOr(root, "breakupScarStep", d.BreakupScarStep),
            breakupScarMax: IntOr(root, "breakupScarMax", d.BreakupScarMax),
            reconcileWarmth: DoubleOr(root, "reconcileWarmth", d.ReconcileWarmth),
            reconcileMaxTension: IntOr(root, "reconcileMaxTension", d.ReconcileMaxTension),
            attachedWarmthThreshold: DoubleOr(root, "attachedWarmthThreshold", d.AttachedWarmthThreshold),
            stages: stages,
            versionDefaultStage: verMap.Count > 0 ? verMap : d.VersionDefaultStage,
            emotions: emotions,
            defaultEmotion: StrOr(root, "defaultEmotion", d.DefaultEmotion),
            expressions: expressions,
            defaultExpression: StrOr(root, "defaultExpression", d.DefaultExpression),
            reactions: reactions.Count > 0 ? reactions : d.Reactions);
    }

    public ReactionDefinition? FindReaction(string? key)
    {
        if (string.IsNullOrWhiteSpace(key)) return null;
        foreach (var r in Reactions)
            if (string.Equals(r.Key, key.Trim(), StringComparison.Ordinal)) return r;
        return null;
    }

    public StageDefinition ResolveStage(double warmth)
    {
        var chosen = Stages[0];
        foreach (var s in Stages)
        {
            if (warmth >= s.MinWarmth) chosen = s;
        }
        return chosen;
    }

    public StageDefinition? FindStage(string? key)
    {
        if (string.IsNullOrWhiteSpace(key)) return null;
        foreach (var s in Stages)
        {
            if (string.Equals(s.Key, key, StringComparison.OrdinalIgnoreCase)) return s;
        }
        return null;
    }

    public string NormalizeEmotion(string? emotion)
    {
        if (!string.IsNullOrWhiteSpace(emotion))
        {
            var trimmed = emotion.Trim();
            if (_emotionSet.Contains(trimmed)) return trimmed;
        }
        return DefaultEmotion;
    }

    public ExpressionDefinition NormalizeExpression(string? expression)
    {
        if (!string.IsNullOrWhiteSpace(expression))
        {
            var trimmed = expression.Trim();
            if (_exprByKey.TryGetValue(trimmed, out var byKey)) return byKey;
            if (_exprByLabel.TryGetValue(trimmed, out var byLabel)) return byLabel;
        }
        return _exprByKey[DefaultExpression];
    }
}
