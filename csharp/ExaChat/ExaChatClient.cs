// 로컬 llama-server ↔ C# 브리지. .NET 8+ / 외부 패키지 없음 (System.Net.Http + System.Text.Json).
// 이 파일 하나만 C# 프로젝트에 복사해서 쓰면 됨 (ImplicitUsings 없이도 컴파일됨).
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace ExaChat;

/// <summary>
/// 대화 1개 = 인스턴스 1개 (history 를 들고 있음, 스레드 안전 아님: 한 인스턴스에서 동시에 두 턴을 돌리지 말 것).
/// HttpClient 는 <see cref="CreateHttpClient"/> 로 앱 전체에서 1개만 만들어 모든 인스턴스가 공유.
/// </summary>
public sealed class ExaChatClient
{
    /// <summary>로컬 전용 HttpClient. 앱 수명 동안 1개만 만들어 재사용 (keep-alive 연결 유지).</summary>
    /// <param name="apiKey">엔진에 설정한 API 키 (ChatModelHost 가 LLAMA_API_KEY 로 넘긴 키). 없으면 null.</param>
    public static HttpClient CreateHttpClient(int port = 8080, string? apiKey = null)
    {
        var http = NewHttpClient(port);
        if (apiKey is not null)
            http.DefaultRequestHeaders.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", apiKey);
        return http;
    }

    static HttpClient NewHttpClient(int port) => new(new SocketsHttpHandler
    {
        UseProxy = false,                                    // 로컬 전용: 시스템 프록시를 거치지 않음
        PooledConnectionLifetime = Timeout.InfiniteTimeSpan, // 127.0.0.1 은 바뀌지 않으므로 연결을 끝까지 재사용
        ResponseDrainTimeout = TimeSpan.Zero,                // 스트림을 중간에 버리면 즉시 연결을 끊음 → 서버가 생성을 멈춤
                                                             // (기본값이면 최대 2초간 남은 응답을 읽어 슬롯이 계속 바쁨)
        // ConnectTimeout 은 기본값(무한) 유지: 서버가 꺼져 있으면 Windows 가 약 2초 뒤 연결 거부 → HttpRequestException
    })
    {
        BaseAddress = new Uri($"http://127.0.0.1:{port}/"),  // "localhost" 금지: Windows 는 ::1 을 먼저 시도해 새 연결마다 약 2초 늦어짐
        Timeout = Timeout.InfiniteTimeSpan,                  // 시간 제한은 FirstTokenTimeout / IdleTimeout 으로 건다
    };

    readonly HttpClient _http;
    readonly string _system;
    readonly List<JsonObject> _history = new(); // user/assistant 만. system 은 매번 맨 앞에 붙임

    /// <summary>요청에 함께 보내는 이전 대화 쌍 수 상한. 학습 샘플이 짧아(최대 503토큰) 너무 긴 history 는 말투가 흐려짐.</summary>
    public int MaxHistoryPairs { get; init; } = 6;
    public int MaxTokens { get; init; } = 256;
    public double Temperature { get; init; } = 0.7;
    /// <summary>true 면 서버가 직전 요청과 겹치는 앞부분(system + 이전 턴들)의 KV 캐시를 재사용.</summary>
    public bool CachePrompt { get; init; } = true;
    /// <summary>요청부터 첫 응답 조각까지의 상한 (프롬프트 처리 포함).</summary>
    public TimeSpan FirstTokenTimeout { get; init; } = TimeSpan.FromMinutes(2);
    /// <summary>응답 조각 사이 최대 공백. 넘으면 서버가 멈춘 것으로 보고 TimeoutException.</summary>
    public TimeSpan IdleTimeout { get; init; } = TimeSpan.FromSeconds(20);
    /// <summary>
    /// 마지막 user 턴 맨 앞에만 붙이는 블록 (moe: "[상태] 버전=v1", 있으면 뒤에 "\n[기억] …"). history 에는 남기지 않음
    /// — 학습 데이터(moe/format/INPUT_FORMAT.md)와 같은 위치. null 이면 붙이지 않음(exa).
    /// </summary>
    public string? State { get; set; }
    /// <summary>요청에 적용할 LoRA 어댑터 ID (null 이면 lora 필드 생략; 빈 배열 전송 금지).</summary>
    public int? LoraId { get; set; }
    /// <summary>적용할 LoRA 어댑터의 배율.</summary>
    public double LoraScale { get; set; } = 1.0;

    /// <summary>마지막 응답의 서버 측 시간 정보 (CacheN = 캐시 재사용 토큰, PromptN = 새로 처리한 토큰).</summary>
    public Timings? LastTimings { get; private set; }
    /// <summary>마지막 응답의 종료 이유: "stop"(정상) 또는 "length"(MaxTokens 에서 잘림).</summary>
    public string? LastFinishReason { get; private set; }
    /// <summary>현재 보관 중인 대화 쌍 수. 정리는 다음 요청 직전에 하므로 턴 직후에는 상한 + 1 까지 될 수 있음.</summary>
    public int HistoryPairs => _history.Count / 2;

    /// <param name="systemPrompt">학습 때와 글자까지 같은 인물 카드 (data/exa_system.txt).</param>
    public ExaChatClient(HttpClient http, string systemPrompt)
    {
        _http = http;
        _system = systemPrompt.Replace("\r\n", "\n").Trim(); // 학습은 LF + strip(). Windows 체크아웃(autocrlf)이면 카드 파일이 CRLF
    }

    /// <summary>응답을 토큰 조각 단위로 흘려보냄. 끝까지 받은 경우에만 이번 턴을 history 에 추가.</summary>
    public async IAsyncEnumerable<string> StreamAsync(string userText, [EnumeratorCancellation] CancellationToken ct = default)
    {
        // 한도를 넘으면 최근 절반(올림)만 남기고 한 번에 버림.
        // 서버 캐시는 앞부분이 정확히 같아야 재사용되므로, 한 쌍씩 버리면 매 턴 캐시가 끊기고 이렇게 하면 몇 턴에 한 번만 끊김.
        if (_history.Count > MaxHistoryPairs * 2)
            _history.RemoveRange(0, _history.Count - (MaxHistoryPairs + 1) / 2 * 2);

        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(FirstTokenTimeout);
        LastTimings = null;
        LastFinishReason = null;

        HttpResponseMessage res;
        while (true)
        {
            try
            {
                using var req = BuildRequest(userText);
                res = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, cts.Token).ConfigureAwait(false);
                if (res.IsSuccessStatusCode) break;
                var err = await res.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
                res.Dispose();
                // 컨텍스트(-c) 초과: 오래된 쌍을 버리고 다시 보냄 (긴 붙여넣기 등). 더 버릴 게 없으면 오류.
                if (res.StatusCode == HttpStatusCode.BadRequest && err.Contains("exceed_context_size_error") && _history.Count >= 2)
                {
                    _history.RemoveRange(0, 2);
                    continue;
                }
                throw new HttpRequestException($"llama-server {(int)res.StatusCode}: {err}", null, res.StatusCode);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                throw new TimeoutException($"llama-server 가 {FirstTokenTimeout.TotalSeconds:F0}초 안에 응답하지 않음");
            }
        }

        using (res)
        {
            using var reader = new StreamReader(await res.Content.ReadAsStreamAsync(cts.Token).ConfigureAwait(false), Encoding.UTF8);
            var reply = new StringBuilder();
            var done = false;
            while (true)
            {
                string? line;
                try { line = await reader.ReadLineAsync(cts.Token).ConfigureAwait(false); }
                catch (OperationCanceledException) when (!ct.IsCancellationRequested)
                {
                    throw new TimeoutException("llama-server 응답이 멈춤 (FirstTokenTimeout/IdleTimeout 초과)");
                }
                if (line is null) break;                                         // 본문 끝 (정상이면 [DONE] 뒤)
                if (!line.StartsWith("data: ", StringComparison.Ordinal)) continue; // SSE 빈 줄·주석 무시
                cts.CancelAfter(IdleTimeout);                                    // 데이터가 왔으니 공백 타이머 재시작
                if (line == "data: [DONE]") { done = true; continue; }           // 끝까지 읽어야 연결이 풀로 돌아감

                var chunk = JsonNode.Parse(line[6..]);
                if (chunk?["error"] is JsonNode error)
                    throw new HttpRequestException($"llama-server 스트림 오류: {error.ToJsonString()}");
                if (chunk?["timings"] is JsonObject t)
                    LastTimings = Timings.From(t);
                if (chunk?["choices"] is JsonArray { Count: > 0 } choices)
                {
                    if (choices[0]?["finish_reason"] is JsonValue fr && fr.GetValue<string>() is { } reason)
                        LastFinishReason = reason;
                    if (choices[0]?["delta"]?["content"] is JsonValue v && v.GetValue<string>() is { Length: > 0 } piece)
                    {
                        reply.Append(piece);
                        yield return piece;
                    }
                }
            }
            if (!done) throw new IOException("llama-server 응답이 [DONE] 없이 끊김");

            // 템플릿이 어차피 trim 하므로 정리해서 저장. 참고: history 의 assistant 턴은 빈 <think> 없이 렌더링되므로
            // (학습 형식) 직전 응답 부분은 매 턴 다시 처리됨 — CPU 전용이면 ChatModelHost 가 --cache-reuse 8 로 줄임.
            _history.Add(Msg("user", userText));
            _history.Add(Msg("assistant", reply.ToString().Trim()));
        }
    }

    /// <summary>
    /// 앱 시작 시 1회: 모델 첫 실행 지연(GPU 초기화 등)을 미리 치르고 system 프롬프트를 KV 캐시에 올려 둔다.
    /// history 에는 남기지 않음. (Kanana 템플릿은 user 메시지가 없으면 오류라 짧은 user 를 붙임)
    /// </summary>
    public async Task WarmUpAsync(CancellationToken ct = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(FirstTokenTimeout);
        var body = new JsonObject
        {
            ["messages"] = new JsonArray(Msg("system", _system), Msg("user", "안녕")),
            ["max_tokens"] = 1,
            ["cache_prompt"] = true,
        };
        if (LoraId is int loraId)
        {
            body["lora"] = new JsonArray(new JsonObject { ["id"] = loraId, ["scale"] = LoraScale });
        }
        using var content = new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
        try
        {
            using var res = await _http.PostAsync("v1/chat/completions", content, cts.Token).ConfigureAwait(false);
            res.EnsureSuccessStatusCode();
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)  // StreamAsync 와 같은 예외로
        {
            throw new TimeoutException($"llama-server 가 {FirstTokenTimeout.TotalSeconds:F0}초 안에 응답하지 않음");
        }
    }

    /// <summary>스트리밍이 필요 없을 때: 전체 응답을 한 번에 받음.</summary>
    public async Task<string> AskAsync(string userText, CancellationToken ct = default)
    {
        var sb = new StringBuilder();
        await foreach (var piece in StreamAsync(userText, ct).ConfigureAwait(false)) sb.Append(piece);
        return sb.ToString().Trim();
    }

    public void Reset() => _history.Clear();

    /// <summary>최근 maxPairs 쌍의 대화 기록을 (role, content) 목록으로 반환.</summary>
    public IReadOnlyList<(string Role, string Content)> GetRecentHistory(int maxPairs)
    {
        if (maxPairs <= 0 || _history.Count == 0) return Array.Empty<(string, string)>();
        int take = Math.Min(_history.Count, maxPairs * 2);
        int start = _history.Count - take;
        var list = new List<(string, string)>(take);
        for (int i = start; i < _history.Count; i++)
        {
            var obj = _history[i];
            var role = obj["role"]?.GetValue<string>() ?? "";
            var content = obj["content"]?.GetValue<string>() ?? "";
            list.Add((role, content));
        }
        return list;
    }

    internal HttpRequestMessage BuildRequest(string userText)
    {
        var messages = new JsonArray(Msg("system", _system));
        foreach (var m in _history) messages.Add(m.DeepClone());
        messages.Add(Msg("user", State is null ? userText : $"{State}\n{userText}"));
        var body = new JsonObject
        {
            ["messages"] = messages,
            ["stream"] = true,
            ["stream_options"] = new JsonObject { ["include_usage"] = true }, // 마지막 조각에 timings/usage 포함
            ["max_tokens"] = MaxTokens,
            ["temperature"] = Temperature,
            ["cache_prompt"] = CachePrompt,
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

    static JsonObject Msg(string role, string content) => new() { ["role"] = role, ["content"] = content };
}

/// <summary>llama-server timings (단위: ms, tok/s).</summary>
public sealed record Timings(int CacheN, int PromptN, double PromptMs, int PredictedN, double PredictedMs, double PredictedPerSecond)
{
    // 리플렉션 없이 직접 읽음 (트리밍·Native AOT 앱에서도 동작)
    internal static Timings From(JsonObject t)
    {
        double N(string k) => t[k] is JsonValue v ? v.GetValue<double>() : 0;
        return new((int)N("cache_n"), (int)N("prompt_n"), N("prompt_ms"), (int)N("predicted_n"), N("predicted_ms"), N("predicted_per_second"));
    }
}
