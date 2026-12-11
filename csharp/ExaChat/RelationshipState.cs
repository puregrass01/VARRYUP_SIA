using System;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace ExaChat;

/// <summary>
/// 7차원 관계 스탯: 5개 친밀도 축(Affection, Trust, Chemistry, Comfort, Respect)의 산술 평균이 Warmth 를 결정하고,
/// Curiosity 와 Tension 은 독립 축으로 동작한다. 모든 값은 [0, 100] 정수로 클램핑된다.
/// </summary>
public sealed record RelationshipStats(
    int Affection,
    int Trust,
    int Chemistry,
    int Comfort,
    int Respect,
    int Curiosity,
    int Tension)
{
    public static RelationshipStats Default { get; } = new(5, 5, 5, 5, 5, 10, 0);

    public double Warmth => (Affection + Trust + Chemistry + Comfort + Respect) / 5.0;

    public RelationshipStats ClampAll(int min, int max) => new(
        Clamp(Affection, min, max),
        Clamp(Trust, min, max),
        Clamp(Chemistry, min, max),
        Clamp(Comfort, min, max),
        Clamp(Respect, min, max),
        Clamp(Curiosity, min, max),
        Clamp(Tension, min, max));

    public RelationshipStats ApplyClamped(RelationshipDelta delta, StateVocab vocab) => new(
        Clamp(Affection + delta.Affection, vocab.StatMin, vocab.StatMax),
        Clamp(Trust + delta.Trust, vocab.StatMin, vocab.StatMax),
        Clamp(Chemistry + delta.Chemistry, vocab.StatMin, vocab.StatMax),
        Clamp(Comfort + delta.Comfort, vocab.StatMin, vocab.StatMax),
        Clamp(Respect + delta.Respect, vocab.StatMin, vocab.StatMax),
        Clamp(Curiosity + delta.Curiosity, vocab.StatMin, vocab.StatMax),
        Clamp(Tension + delta.Tension, vocab.StatMin, vocab.StatMax));

    static int Clamp(int value, int min, int max) => Math.Max(min, Math.Min(max, value));
}

public sealed record RelationshipDelta(
    int Affection = 0,
    int Trust = 0,
    int Chemistry = 0,
    int Comfort = 0,
    int Respect = 0,
    int Curiosity = 0,
    int Tension = 0)
{
    public static RelationshipDelta Zero { get; } = new();

    public bool IsZero =>
        Affection == 0 && Trust == 0 && Chemistry == 0 &&
        Comfort == 0 && Respect == 0 && Curiosity == 0 && Tension == 0;

    public RelationshipDelta Clamp(int maxDelta, int maxTensionDelta) => new(
        Math.Clamp(Affection, -maxDelta, maxDelta),
        Math.Clamp(Trust, -maxDelta, maxDelta),
        Math.Clamp(Chemistry, -maxDelta, maxDelta),
        Math.Clamp(Comfort, -maxDelta, maxDelta),
        Math.Clamp(Respect, -maxDelta, maxDelta),
        Math.Clamp(Curiosity, -maxDelta, maxDelta),
        Math.Clamp(Tension, -maxDelta, maxTensionDelta));

    public RelationshipDelta Combine(RelationshipDelta other) => new(
        Affection + other.Affection,
        Trust + other.Trust,
        Chemistry + other.Chemistry,
        Comfort + other.Comfort,
        Respect + other.Respect,
        Curiosity + other.Curiosity,
        Tension + other.Tension);
}

public sealed record RelationshipFlags(
    bool Offended = false,
    bool OnTheRocks = false,
    bool BrokenUp = false,
    int BreakupCount = 0,
    bool EverAttached = false);

/// <summary>
/// C# 단일 진실 원천(Server-Authoritative) 관계 상태 머신.
/// LLM 은 델타·감정·표정 후보만 제안하고, 클램핑·단계 판정·위기/결별 전이는 여기서 결정적으로 처리한다.
/// </summary>
public sealed record RelationshipState(
    int SchemaVersion,
    string CharacterId,
    string StoryVersion,
    RelationshipStats Stats,
    string Emotion,
    string Expression,
    RelationshipFlags Flags,
    int TurnCount,
    string LastNote,
    DateTimeOffset UpdatedAtUtc)
{
    public double Warmth => Stats.Warmth;

    public StageDefinition GetStage(StateVocab vocab) => vocab.ResolveStage(Warmth);

    /// <summary>
    /// 새 관계: 친밀도 5축을 버전의 기본 단계(state_vocab.json versionDefaultStage) 하한에서 시작
    /// → tsv_to_turns.py --include-emote 학습 태그와 같은 단계 (v1 처음 만난 사이, v2 조금 친해짐 …).
    /// </summary>
    public static RelationshipState CreateInitial(string characterId, string storyVersion, StateVocab vocab)
    {
        var version = string.IsNullOrWhiteSpace(storyVersion) ? "v1" : storyVersion;
        var d = RelationshipStats.Default;
        int seed = vocab.VersionDefaultStage.TryGetValue(version, out var key) && vocab.FindStage(key) is { } stage
            ? Math.Max(d.Affection, (int)Math.Ceiling(stage.MinWarmth))
            : d.Affection;
        var stats = (d with { Affection = seed, Trust = seed, Chemistry = seed, Comfort = seed, Respect = seed }).ClampAll(vocab.StatMin, vocab.StatMax);
        return new(
            SchemaVersion: vocab.SchemaVersion,
            CharacterId: characterId,
            StoryVersion: version,
            Stats: stats,
            Emotion: vocab.DefaultEmotion,
            Expression: vocab.DefaultExpression,
            // FromJson 과 같은 규칙: 시작 warmth 가 애착 임계 이상(v3 getting-close=45)이면 애착 이력 있음 → 재시작해도 결과 동일
            Flags: new RelationshipFlags(EverAttached: stats.Warmth >= vocab.AttachedWarmthThreshold),
            TurnCount: 0,
            LastNote: "",
            UpdatedAtUtc: DateTimeOffset.UtcNow);
    }

    public RelationshipState ApplyTurn(
        RelationshipDelta rawDelta,
        int engagement,
        string? proposedEmotion,
        string? proposedExpression,
        string? note,
        StateVocab vocab,
        bool isHostile = false,
        bool incrementTurn = true,
        bool clampDelta = true)
    {
        // clampDelta=false: 게임 시스템 이벤트(선물·미니게임·스토리)는 판정용 턴당 상한 없이 [StatMin, StatMax] 범위만 적용
        var clamped = clampDelta ? rawDelta.Clamp(vocab.MaxEvalDelta, vocab.MaxTensionDelta) : rawDelta;
        var nextStats = Stats.ApplyClamped(clamped, vocab);
        var nextWarmth = nextStats.Warmth;
        bool everAttached = Flags.EverAttached || nextWarmth >= vocab.AttachedWarmthThreshold;

        int scar = Math.Min(vocab.BreakupScarMax, Math.Max(0, Flags.BreakupCount) * vocab.BreakupScarStep);
        double warmthFloor = vocab.OnTheRocksWarmthFloor + scar;
        int tensionCeil = Math.Max(40, vocab.OnTheRocksTensionCeil - scar);

        bool offended = Flags.Offended;
        if (isHostile || (engagement <= -2 && clamped.Tension > 0))
            offended = true;
        else if (!isHostile && engagement >= 1 && nextStats.Tension < vocab.TensionHighThreshold)
            offended = false;

        bool onTheRocks = Flags.OnTheRocks;
        bool brokenUp = Flags.BrokenUp;
        int breakupCount = Math.Max(0, Flags.BreakupCount);

        if (brokenUp)
        {
            if (nextWarmth >= vocab.ReconcileWarmth + scar && nextStats.Tension <= vocab.ReconcileMaxTension)
            {
                brokenUp = false;
                onTheRocks = false;
                offended = false;
            }
        }
        else if (everAttached)
        {
            bool inTrouble = nextWarmth < warmthFloor || nextStats.Tension > tensionCeil;
            bool catastrophic = nextWarmth < warmthFloor - vocab.BreakupHardMargin
                             || nextStats.Tension > tensionCeil + vocab.BreakupHardMargin;
            // 결별은 이번 턴이 관계를 악화시켰을 때만. 칭찬으로 애착 임계를 처음 넘는 턴이나 외부 편집 직후의 일상 턴은
            // 쌓인 tension·낮은 warmth 가 있어도 위기(OnTheRocks)까지만
            bool worsening = isHostile || engagement <= -2 || nextStats.Tension > Stats.Tension;
            if (!inTrouble)
            {
                onTheRocks = false;
            }
            else if (worsening && (catastrophic || onTheRocks))
            {
                brokenUp = true;
                onTheRocks = false;
                breakupCount++;
            }
            else
            {
                onTheRocks = true;
            }
        }
        else
        {
            onTheRocks = false;
            brokenUp = false;
        }

        string nextEmotion = vocab.NormalizeEmotion(string.IsNullOrWhiteSpace(proposedEmotion) ? Emotion : proposedEmotion);
        string nextExpression = vocab.NormalizeExpression(string.IsNullOrWhiteSpace(proposedExpression) ? Expression : proposedExpression).Key;
        if (brokenUp)
        {
            if (isHostile && nextExpression is not ("angry" or "sad"))
                nextExpression = "angry";
            else if (nextExpression is "neutral" or "smile" or "blush" or "excited")
                nextExpression = "sad";
            // 표정과 같은 이유로 긍정 감정도 막음 ("감정=설렘 | 표정=슬픔" 같은 모순 지시 방지)
            if (nextEmotion is "기쁨" or "설렘" or "고마움")
                nextEmotion = vocab.NormalizeEmotion(isHostile ? "화남" : "서운함");
        }

        return new RelationshipState(
            SchemaVersion: vocab.SchemaVersion,
            CharacterId: CharacterId,
            StoryVersion: StoryVersion,
            Stats: nextStats,
            Emotion: nextEmotion,
            Expression: nextExpression,
            Flags: new RelationshipFlags(offended, onTheRocks, brokenUp, breakupCount, everAttached),
            TurnCount: incrementTurn ? TurnCount + 1 : TurnCount,
            LastNote: note is null ? LastNote : note.Trim(),
            UpdatedAtUtc: DateTimeOffset.UtcNow);
    }

    /// <summary>
    /// ExaChatClient.State 에 주입하는 한 줄 상태 문자열. 숫자는 절대 포함하지 않는다.
    /// </summary>
    public string FormatPromptState(StateVocab vocab)
    {
        var stage = GetStage(vocab);
        var expr = vocab.NormalizeExpression(Expression);
        var tone = stage.SpeechTone;
        if (Flags.BrokenUp)
            tone = vocab.BrokenUpToneHint;  // 결별 중엔 단계 어조(예: 깊은 애정)를 붙이지 않음 — 정반대 지시가 한 줄에 같이 들어감
        else if (Flags.OnTheRocks)
            tone = $"{tone}, {vocab.OnTheRocksToneHint}";
        else if (Stats.Tension >= vocab.TensionHighThreshold)
            tone = $"{tone}, {vocab.TensionToneHint}";
        else if (Flags.Offended)
            tone = $"{tone}, {vocab.OffendedToneHint}";

        return $"[상태] 버전={StoryVersion} | 관계={stage.Label} | 감정={Emotion} | 표정={expr.Label} | 어조={tone}";
    }

    public JsonObject ToJson(StateVocab vocab)
    {
        var stage = GetStage(vocab);
        var expr = vocab.NormalizeExpression(Expression);
        return new JsonObject
        {
            ["schemaVersion"] = SchemaVersion,
            ["characterId"] = CharacterId,
            ["storyVersion"] = StoryVersion,
            ["stats"] = new JsonObject
            {
                ["affection"] = Stats.Affection,
                ["trust"] = Stats.Trust,
                ["chemistry"] = Stats.Chemistry,
                ["comfort"] = Stats.Comfort,
                ["respect"] = Stats.Respect,
                ["curiosity"] = Stats.Curiosity,
                ["tension"] = Stats.Tension,
            },
            ["warmth"] = Math.Round(Warmth, 2),
            ["stage"] = stage.Key,
            ["stageLabel"] = stage.Label,
            ["emotion"] = Emotion,
            ["expression"] = expr.Key,
            ["flags"] = new JsonObject
            {
                ["offended"] = Flags.Offended,
                ["onTheRocks"] = Flags.OnTheRocks,
                ["brokenUp"] = Flags.BrokenUp,
                ["breakupCount"] = Flags.BreakupCount,
                ["everAttached"] = Flags.EverAttached,
            },
            ["turnCount"] = TurnCount,
            ["lastNote"] = LastNote,
            ["updatedAtUtc"] = UpdatedAtUtc.ToString("O", CultureInfo.InvariantCulture),
        };
    }

    public static RelationshipState FromJson(
        JsonObject obj,
        string fallbackCharacterId,
        string fallbackStoryVersion,
        StateVocab vocab)
    {
        // 게임 쪽 직렬화기가 60.0 처럼 실수로 쓰면 int 변환이 실패함 → 반올림해서 받음 (기본값 5 로 덮어쓰면 스탯 소실)
        static int IntOr(JsonObject? o, string key, int fallback) =>
            o is null || o[key] is not JsonValue v ? fallback
            : v.TryGetValue<int>(out var n) ? n
            : v.TryGetValue<double>(out var x) && double.IsFinite(x) ? (int)Math.Round(Math.Clamp(x, int.MinValue, int.MaxValue))
            : fallback;
        static bool BoolOr(JsonObject? o, string key, bool fallback) =>
            o is not null && o[key] is JsonValue v && v.TryGetValue<bool>(out var b) ? b : fallback;
        static string StrOr(JsonObject? o, string key, string fallback) =>
            o is not null && o[key] is JsonValue v && v.TryGetValue<string>(out var s) && !string.IsNullOrWhiteSpace(s) ? s : fallback;

        var d = RelationshipStats.Default;
        var so = obj["stats"] as JsonObject;
        // warmth/stage 는 stats 에서 매번 재계산하므로 외부에서 JSON stats 를 수정해 저장해도 즉시 반영된다.
        var stats = new RelationshipStats(
            IntOr(so, "affection", d.Affection),
            IntOr(so, "trust", d.Trust),
            IntOr(so, "chemistry", d.Chemistry),
            IntOr(so, "comfort", d.Comfort),
            IntOr(so, "respect", d.Respect),
            IntOr(so, "curiosity", d.Curiosity),
            IntOr(so, "tension", d.Tension)).ClampAll(vocab.StatMin, vocab.StatMax);

        var fo = obj["flags"] as JsonObject;
        bool everAttached = BoolOr(fo, "everAttached", false) || stats.Warmth >= vocab.AttachedWarmthThreshold;
        var flags = new RelationshipFlags(
            Offended: BoolOr(fo, "offended", false),
            OnTheRocks: BoolOr(fo, "onTheRocks", false),
            BrokenUp: BoolOr(fo, "brokenUp", false),
            BreakupCount: Math.Max(0, IntOr(fo, "breakupCount", 0)),
            EverAttached: everAttached);

        var updatedStr = StrOr(obj, "updatedAtUtc", "");
        var updatedAt = DateTimeOffset.TryParse(updatedStr, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var parsedDt)
            ? parsedDt
            : DateTimeOffset.UtcNow;

        return new RelationshipState(
            SchemaVersion: IntOr(obj, "schemaVersion", vocab.SchemaVersion),
            CharacterId: StrOr(obj, "characterId", fallbackCharacterId),
            StoryVersion: StrOr(obj, "storyVersion", fallbackStoryVersion),
            Stats: stats,
            Emotion: vocab.NormalizeEmotion(StrOr(obj, "emotion", vocab.DefaultEmotion)),
            Expression: vocab.NormalizeExpression(StrOr(obj, "expression", vocab.DefaultExpression)).Key,
            Flags: flags,
            TurnCount: Math.Max(0, IntOr(obj, "turnCount", 0)),
            LastNote: obj["lastNote"] is JsonValue nv && nv.TryGetValue<string>(out var ns) ? ns : "",
            UpdatedAtUtc: updatedAt);
    }
}

/// <summary>
/// 캐릭터별 관계 JSON 파일의 로드 및 원자적 저장(임시 파일 기록 후 교체).
/// </summary>
public static class RelationshipStore
{
    static readonly JsonWriterOptions WriterOptions = new()
    {
        Indented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    public static RelationshipState LoadOrCreate(string filePath, string characterId, string storyVersion, StateVocab vocab)
    {
        if (!File.Exists(filePath))
        {
            var initial = RelationshipState.CreateInitial(characterId, storyVersion, vocab);
            SaveAtomic(filePath, initial, vocab);
            return initial;
        }
        var raw = File.ReadAllText(filePath, Encoding.UTF8);
        var obj = JsonNode.Parse(raw)?.AsObject()
            ?? throw new InvalidDataException($"관계 JSON 파일이 올바른 객체가 아님: {filePath}");
        return RelationshipState.FromJson(obj, characterId, storyVersion, vocab);
    }

    /// <summary>임시 파일에 쓰고 디스크에 플러시한 뒤 교체. 쓴 내용을 돌려준다 (호출 측이 파일을 다시 읽으면 그 사이 외부 편집을 자기 것으로 착각).</summary>
    public static string SaveAtomic(string filePath, RelationshipState state, StateVocab vocab)
    {
        var full = Path.GetFullPath(filePath);
        var dir = Path.GetDirectoryName(full);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        var buffer = new MemoryStream();
        using (var writer = new Utf8JsonWriter(buffer, WriterOptions))
        {
            state.ToJson(vocab).WriteTo(writer);
        }
        buffer.WriteByte((byte)'\n');
        var bytes = buffer.ToArray();

        var tmp = full + $".{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                fs.Write(bytes);
                fs.Flush(flushToDisk: true);  // 전원 차단 시 빈/NUL 파일로 교체되지 않게
            }
            File.Move(tmp, full, overwrite: true);
        }
        catch
        {
            try { File.Delete(tmp); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            throw;
        }
        return Encoding.UTF8.GetString(bytes);
    }
}
