// 측정·검증용: dotnet ExaChat.dll [port] [system 파일] [--warmup | --selftest | --ctxtest | --emotetest | --emotelive]
//   기본       연결 지연 / 3턴 대화 캐시 on·off 측정
//   --selftest 기록 정리 후 캐시 유지, 스트림 중간 중단 후 다음 턴 지연, 시간 제한 예외 (서버 -c 4096)
//   --ctxtest  컨텍스트 초과 시 자동 복구 (서버를 -c 512 로 띄워서 실행)
//   --emotetest 오프라인 관계/감정/표정/JSON/Pre-Reply 파이프라인 단위 테스트 (서버 불필요)
//   --emotelive [port] [cardPath] [jsonPath] [--turns "m1|m2"]  실제 llama-server 연동 확인
//   host <엔진.exe> <모델.gguf> <system 파일>   엔진 실행 관리 검증 (ChatModelHost 가 직접 띄움)
using System.Diagnostics;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json.Nodes;
using ExaChat;

Console.OutputEncoding = Encoding.UTF8;
if (args.Contains("--emotetest")) { await EmoteTest(); return; }
if (args.Contains("--emotelive")) { await EmoteLive(args); return; }
if (args.Length > 0 && args[0] is "host" or "host-orphan-child") { await HostTest(args); return; }
var pos = args.Where(a => !a.StartsWith("--")).ToArray();  // [port] [system 파일] 은 플래그 앞뒤 어디든 (플래그만 줘도 됨)
int port = pos.Length > 0 ? int.Parse(pos[0]) : 8080;
string system = File.ReadAllText(pos.Length > 1 ? pos[1] : "data/exa_system.txt", Encoding.UTF8);
var http = ExaChatClient.CreateHttpClient(port);

// 서버 준비 대기 (모델 로딩 중이면 503)
for (int i = 0; ; i++)
{
    try { if ((await http.GetAsync("health")).IsSuccessStatusCode) break; } catch (HttpRequestException) { }
    if (i > 240) throw new TimeoutException("llama-server 가 준비되지 않음");
    await Task.Delay(500);
}

if (args.Contains("--selftest")) { await SelfTest(); return; }
if (args.Contains("--ctxtest")) { await CtxTest(); return; }

// 1) 첫 연결 지연: localhost vs 127.0.0.1 (매번 새 HttpClient = 새 TCP 연결)
foreach (var host in new[] { "localhost", "127.0.0.1" })
{
    var ms = new List<double>();
    for (int i = 0; i < 3; i++)
    {
        using var fresh = new HttpClient { BaseAddress = new Uri($"http://{host}:{port}/") };
        var sw = Stopwatch.StartNew();
        (await fresh.GetAsync("health")).EnsureSuccessStatusCode();
        ms.Add(sw.Elapsed.TotalMilliseconds);
    }
    Console.WriteLine($"[연결] {host,-10} 새 연결 첫 요청: {string.Join(", ", ms.Select(x => $"{x:F0}ms"))}");
}
{
    var sw = Stopwatch.StartNew();
    for (int i = 0; i < 50; i++) (await http.GetAsync("health")).EnsureSuccessStatusCode();
    Console.WriteLine($"[연결] keep-alive 재사용 요청 평균: {sw.Elapsed.TotalMilliseconds / 50:F2}ms");
}

// 2) 시작 예열 (서버를 막 띄운 직후 1회)
if (args.Contains("--warmup"))
{
    var sw = Stopwatch.StartNew();
    await new ExaChatClient(http, system).WarmUpAsync();
    Console.WriteLine($"[예열] {sw.Elapsed.TotalMilliseconds:F0}ms");
}

// 3) 3턴 대화: 프롬프트 캐시 on/off (탐욕 생성으로 두 경우의 대화 내용을 같게)
string[] turns = { "안녕 엑사야! 오늘 뭐 했어?", "나 요즘 시험 때문에 너무 피곤해...", "엑사는 피곤할 때 뭐 해?" };
foreach (var cache in new[] { true, false })
{
    var chat = new ExaChatClient(http, system) { CachePrompt = cache, Temperature = 0 };
    for (int i = 0; i < turns.Length; i++)
    {
        var (firstMs, totalMs, text) = await Turn(chat, turns[i]);
        var t = chat.LastTimings!;
        Console.WriteLine($"[캐시 {(cache ? "on " : "off")}] 턴{i + 1}: 첫 토큰 {firstMs,6:F0}ms · 전체 {totalMs,6:F0}ms" +
                          $" | 프롬프트 새로 처리 {t.PromptN,4} / 캐시 재사용 {t.CacheN,4} ({t.PromptMs,5:F0}ms)" +
                          $" | 생성 {t.PredictedN,3}토큰 {t.PredictedPerSecond,5:F1} tok/s");
        if (cache) Console.WriteLine($"      엑사: {text.Replace("\n", " / ")}");
    }
}

async Task<(double firstMs, double totalMs, string text)> Turn(ExaChatClient chat, string user)
{
    var sw = Stopwatch.StartNew();
    double first = -1;
    var sb = new StringBuilder();
    await foreach (var piece in chat.StreamAsync(user))
    {
        if (first < 0) first = sw.Elapsed.TotalMilliseconds;
        sb.Append(piece);
    }
    return (first, sw.Elapsed.TotalMilliseconds, sb.ToString().Trim());
}

void Check(bool ok, string what)
{
    Console.WriteLine($"  {(ok ? "PASS" : "FAIL")} {what}");
    if (!ok) Environment.ExitCode = 1;
}

async Task SelfTest()
{
    // (a) 기록 정리: MaxHistoryPairs=2 → 4턴째·6턴째에 1쌍만 남기고 정리. 정리하지 않은 턴은 직전 요청의 앞부분을 재사용해야 함
    Console.WriteLine("[a] 기록 정리 후 캐시 유지 (MaxHistoryPairs=2)");
    var chat = new ExaChatClient(http, system) { MaxHistoryPairs = 2, Temperature = 0, MaxTokens = 48 };
    string[] q = { "안녕 엑사야!", "오늘 뭐 읽었어?", "재밌었어?", "나도 읽어볼까?", "언제 같이 도서관 갈래?", "좋아, 내일 보자!", "잘 자 엑사야" };
    var cacheN = new List<int>();
    for (int i = 0; i < q.Length; i++)
    {
        int before = chat.HistoryPairs;
        await Turn(chat, q[i]);
        cacheN.Add(chat.LastTimings!.CacheN);
        Console.WriteLine($"    턴{i + 1}: 요청 전 기록 {before}쌍 → 캐시 재사용 {chat.LastTimings.CacheN,4} / 새로 처리 {chat.LastTimings.PromptN,4}");
    }
    int sys = cacheN[0];                               // 턴1: system 만 겹침
    Check(new[] { 1, 2, 4, 6 }.All(i => cacheN[i] > sys + 15), "정리하지 않은 턴(2,3,5,7)은 system 보다 길게 재사용");
    Check(chat.HistoryPairs <= 3, $"보관 기록은 상한+1 이하, 요청에는 상한 이하만 실림 (현재 {chat.HistoryPairs}쌍)");

    // (b) 스트림 중간 중단: 첫 조각만 받고 break → 서버가 즉시 멈춰야 다음 턴이 바로 시작됨
    Console.WriteLine("[b] 스트림 중간 중단 후 다음 턴 지연");
    var longChat = new ExaChatClient(http, system) { MaxTokens = 256, Temperature = 0 };
    await foreach (var _ in longChat.StreamAsync("엑사야, 비 오는 날 읽기 좋은 책을 다섯 권 골라서 하나씩 자세히 설명해 줘.")) break;
    var (firstMs, _, _) = await Turn(new ExaChatClient(http, system) { MaxTokens = 16 }, "안녕!");
    Console.WriteLine($"    중단 직후 새 요청 첫 토큰: {firstMs:F0}ms");
    Check(firstMs < 1000, "중단한 생성이 다음 요청을 막지 않음 (< 1000ms)");
    Check(longChat.HistoryPairs == 0, "중단한 턴은 기록에 남지 않음");

    // (c) 시간 제한 → TimeoutException
    Console.WriteLine("[c] 시간 제한");
    try
    {
        await new ExaChatClient(http, system) { FirstTokenTimeout = TimeSpan.FromMilliseconds(1) }.AskAsync("안녕");
        Check(false, "TimeoutException 발생");
    }
    catch (TimeoutException) { Check(true, "TimeoutException 발생"); }
}

async Task CtxTest()
{
    // 서버 -c 512 에서 긴 메시지를 이어 보내면 컨텍스트 초과(400) → 오래된 쌍을 버리고 자동 재시도해야 함
    Console.WriteLine("[ctx] 컨텍스트 초과 자동 복구 (서버 -c 512)");
    var chat = new ExaChatClient(http, system) { MaxHistoryPairs = 10, MaxTokens = 32, Temperature = 0 };
    string longText = string.Concat(Enumerable.Repeat("오늘 도서관에서 읽은 소설 이야기를 들려줄게. ", 12));
    int maxPairs = 0;
    for (int i = 0; i < 4; i++)
    {
        int before = chat.HistoryPairs;
        await chat.AskAsync($"{i + 1}번째 이야기: {longText}");
        maxPairs = Math.Max(maxPairs, chat.HistoryPairs);
        Console.WriteLine($"    턴{i + 1}: 요청 전 {before}쌍 → 후 {chat.HistoryPairs}쌍, 프롬프트 {chat.LastTimings!.CacheN + chat.LastTimings.PromptN}토큰");
    }
    Check(chat.HistoryPairs < 4, "초과 시 오래된 쌍을 버리고 계속 대화 (예외 없음)");
}

async Task HostTest(string[] a)
{
    string engine = a[1], model = a[2], sys = File.ReadAllText(a[3], Encoding.UTF8);
    if (a[0] == "host-orphan-child")
    {
        // 강제 종료 시험용 자식: 엔진을 띄우고 PID 를 알린 뒤 대기
        var h = new ChatModelHost(new(engine, model));
        await h.EnsureStartedAsync();
        Console.WriteLine($"READY {h.ProcessId}");
        await Task.Delay(Timeout.Infinite);
    }

    var sw = Stopwatch.StartNew();
    var host = new ChatModelHost(new(engine, model) { IdleSleepSeconds = 3, LogPath = Path.Combine(AppContext.BaseDirectory, "exa-engine.log") });
    await host.EnsureStartedAsync();
    Console.WriteLine($"[host] 시작~준비 {sw.Elapsed.TotalSeconds:F1}s");
    var chat = new ExaChatClient(host.Http, sys) { Temperature = 0, MaxTokens = 48 };
    Console.WriteLine($"  엑사: {(await chat.AskAsync("안녕 엑사야!")).Replace("\n", " / ")}");

    Console.WriteLine("[idle] 3초 유휴 → 모델 내림 → 다음 요청에 자동 재로딩");
    await Task.Delay(TimeSpan.FromSeconds(6));
    Check(await IsSleeping(host.Http), "유휴 후 모델을 메모리에서 내림 (is_sleeping=true)");
    sw.Restart();
    var r2 = await chat.AskAsync("나 왔어!");
    Console.WriteLine($"  다시 올려서 응답까지 {sw.Elapsed.TotalSeconds:F1}s · 엑사: {r2.Replace("\n", " / ")}");
    Check(!await IsSleeping(host.Http), "요청이 오면 모델을 다시 올림");

    Console.WriteLine("[crash] 엔진을 밖에서 강제 종료 → 다음 대화 때 재시작");
    using (var engineProc = Process.GetProcessById(host.ProcessId!.Value)) { engineProc.Kill(); engineProc.WaitForExit(); }
    Check(!host.IsRunning, "엔진 종료 감지");
    sw.Restart();
    await host.EnsureStartedAsync();
    var r3 = await chat.AskAsync("아까 우리 무슨 얘기 했지?");
    Console.WriteLine($"  재시작 + 응답 {sw.Elapsed.TotalSeconds:F1}s · 엑사: {r3.Replace("\n", " / ")}");
    Check(chat.HistoryPairs == 3, "재시작 후에도 같은 HttpClient·대화 객체로 이어짐");

    Console.WriteLine("[stop] StopAsync / DisposeAsync");
    // 종료된 프로세스는 남은 핸들이 정리될 때까지 목록에 잠시 보일 수 있으므로 PID 별 HasExited 로 확인
    static bool Exited(int pid) { try { using var p = Process.GetProcessById(pid); return p.HasExited; } catch (ArgumentException) { return true; } }
    int pid = host.ProcessId!.Value;
    await host.StopAsync();
    Check(Exited(pid), "StopAsync 가 끝나면 엔진이 종료돼 있음");
    sw.Restart();
    // 시작 도중 들어온 두 번째 호출도 모델 로딩이 끝난 뒤에야 반환해야 함 (바로 대화해도 503 없음). 재시작은 같은 포트
    var first = host.EnsureStartedAsync();
    await host.EnsureStartedAsync();
    var r4 = await chat.AskAsync("다시 왔어!");
    await first;
    Console.WriteLine($"  정지 직후 재시작 + 응답 {sw.Elapsed.TotalSeconds:F1}s · 엑사: {r4.Replace("\n", " / ")}");
    Check(r4.Length > 0, "동시 EnsureStartedAsync 후 바로 대화 가능 (같은 포트 재시작)");
    pid = host.ProcessId!.Value;
    await host.DisposeAsync();
    Check(Exited(pid), "DisposeAsync 가 끝나면 엔진이 종료돼 있음");

    Console.WriteLine("[orphan] 앱이 강제 종료되면 엔진도 함께 종료 (Job 객체)");
    var psi = new ProcessStartInfo(Environment.ProcessPath!) { UseShellExecute = false, RedirectStandardOutput = true };
    foreach (var x in new[] { Environment.GetCommandLineArgs()[0], "host-orphan-child", engine, model, a[3] }) psi.ArgumentList.Add(x);
    using var child = Process.Start(psi)!;
    string? line;
    while ((line = await child.StandardOutput.ReadLineAsync()) is not null && !line.StartsWith("READY")) { }
    int enginePid = int.Parse(line!.Split(' ')[1]);
    child.Kill();                                   // TerminateProcess: 정리 코드 없이 죽음 = 앱 크래시와 같음
    await child.WaitForExitAsync();
    await Task.Delay(1500);
    Check(Process.GetProcesses().All(p => p.Id != enginePid), $"자식 앱 강제 종료 후 엔진(PID {enginePid})도 종료됨");
}

static async Task<bool> IsSleeping(HttpClient h) =>
    JsonNode.Parse(await h.GetStringAsync("props"))?["is_sleeping"]?.GetValue<bool>() ?? false;

static void AssertTest(bool ok, string what)
{
    Console.WriteLine($"  {(ok ? "PASS" : "FAIL")} {what}");
    if (!ok) Environment.ExitCode = 1;
}

static string? FindRepoFile(string relativePath)
{
    foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
    {
        var dir = new DirectoryInfo(start);
        while (dir is not null)
        {
            var candidate = Path.Combine(dir.FullName, relativePath);
            if (File.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }
    }
    return null;
}

static async Task EmoteTest()
{
    Console.WriteLine("=== [emotetest] 오프라인 관계·감정·표정·Pre-Reply 파이프라인 검증 ===");

    // 1. Vocab parity with moe/format/state_vocab.json
    var vocabPath = FindRepoFile(Path.Combine("moe", "format", "state_vocab.json"));
    AssertTest(vocabPath is not null, "moe/format/state_vocab.json 탐색");
    var vocab = vocabPath is not null ? StateVocab.LoadFromFile(vocabPath) : StateVocab.Default;
    var def = StateVocab.Default;
    AssertTest(vocab.Stages.Count == 6 && vocab.Emotions.Count == 10 && vocab.Expressions.Count == 8,
        $"어휘 개수 일치 (stages={vocab.Stages.Count}, emotions={vocab.Emotions.Count}, expressions={vocab.Expressions.Count})");
    bool parity = Enumerable.Range(0, 6).All(i =>
        vocab.Stages[i].Key == def.Stages[i].Key
        && Math.Abs(vocab.Stages[i].MinWarmth - def.Stages[i].MinWarmth) < 0.001
        && vocab.Stages[i].Label == def.Stages[i].Label
        && vocab.Stages[i].SpeechTone == def.Stages[i].SpeechTone)
        && vocab.Emotions.SequenceEqual(def.Emotions)
        && vocab.Expressions.Select(e => e.Key).SequenceEqual(def.Expressions.Select(e => e.Key))
        && vocab.Reactions.Count == def.Reactions.Count
        && vocab.Reactions.Zip(def.Reactions).All(p => p.First == p.Second);  // record 값 비교 (key·설명·예시·델타·감정·표정·정규식)
    AssertTest(parity, "state_vocab.json 과 StateVocab.Default 완전 일치 (reactions 포함)");

    // 2. 7-dim math & 6-stage thresholds
    var s0 = RelationshipState.CreateInitial("라비", "v1", vocab);
    AssertTest(Math.Abs(s0.Warmth - 5.0) < 0.001 && s0.GetStage(vocab).Key == "near-strangers",
        "초기 warmth=5.0 및 단계=near-strangers");
    // tsv_to_turns.py --check 의 같은 문자열: 학습 태그(--include-emote) = 새 v2 관계의 런타임 [상태]
    var v2Prompt = RelationshipState.CreateInitial("라비", "v2", vocab).FormatPromptState(vocab);
    AssertTest(v2Prompt == "[상태] 버전=v2 | 관계=조금 친해짐 | 감정=평온 | 표정=무표정 | 어조=편안하고 장난기 섞어, 호감을 드러내기 시작",
        $"새 v2 관계의 [상태] = Python 학습 태그와 동일: {v2Prompt}");
    // v3 기본 단계(getting-close)는 애착 임계(45)에서 시작 → 새로 만든 상태와 재시작(FromJson) 상태의 애착 이력이 같아야 함
    var v3New = RelationshipState.CreateInitial("라비", "v3", vocab);
    var v3Reloaded = RelationshipState.FromJson(v3New.ToJson(vocab), "라비", "v3", vocab);
    AssertTest(v3New.Flags.EverAttached && v3Reloaded.Flags.EverAttached,
        $"새 v3 관계(warmth={v3New.Warmth:F0})는 생성 직후부터 애착 이력 있음 (재시작 후와 동일)");
    // 게임 쪽 직렬화기가 실수(60.0)로 쓴 스탯은 반올림해서 읽음 (예전: 기본값 5 로 바뀌고 다음 턴 결별)
    var fromFloat = RelationshipState.FromJson(JsonNode.Parse(
        "{\"stats\":{\"affection\":60.0,\"trust\":60.4,\"chemistry\":59.6,\"comfort\":60,\"respect\":60,\"curiosity\":10.0,\"tension\":30.6}}")!.AsObject(),
        "라비", "v1", vocab);
    AssertTest(fromFloat.Stats == new RelationshipStats(60, 60, 60, 60, 60, 10, 31),
        $"외부 JSON 의 실수 스탯 반올림 로드: {fromFloat.Stats}");

    var sClamped = s0.ApplyTurn(new RelationshipDelta(99, 99, 99, 99, 99, 99, 99), 3, "기쁨", "smile", "과다 델타 테스트", vocab);
    AssertTest(sClamped.Stats.Affection == 9 && sClamped.Stats.Curiosity == 14 && sClamped.Stats.Tension == 6,
        $"과대 델타 클램핑 (aff={sClamped.Stats.Affection}, cur={sClamped.Stats.Curiosity}, ten={sClamped.Stats.Tension})");

    AssertTest(
        vocab.ResolveStage(0).Key == "near-strangers"
        && vocab.ResolveStage(9.8).Key == "near-strangers"
        && vocab.ResolveStage(10).Key == "acquaintances"
        && vocab.ResolveStage(25).Key == "warming-up"
        && vocab.ResolveStage(45).Key == "getting-close"
        && vocab.ResolveStage(65).Key == "close"
        && vocab.ResolveStage(82).Key == "sweethearts",
        "6단계 warmth 경계값 (0 / 10 / 25 / 45 / 65 / 82) 판정");

    // 3. Shallow vs attached strain, breakup, scar escalation, and reconciliation
    var shallow = s0;
    for (int i = 0; i < 15; i++)
        shallow = shallow.ApplyTurn(new RelationshipDelta(Tension: 6), -3, "화남", "angry", "초반 갈등", vocab, isHostile: true);
    AssertTest(shallow.Stats.Tension == 90 && !shallow.Flags.BrokenUp && !shallow.Flags.OnTheRocks,
        "초반(EverAttached=false) 상태에서는 긴장이 높아도 결별/위기 미진입");

    var attached = RelationshipState.CreateInitial("라비", "v2", vocab) with
    {
        Stats = new RelationshipStats(50, 50, 50, 50, 50, 20, 10),
        Flags = new RelationshipFlags(EverAttached: true),
    };
    // tension 10 -> 78 (> 75, <= 75+12=87): first trouble -> OnTheRocks
    var rocked = attached with { Stats = attached.Stats with { Tension = 74 } };
    rocked = rocked.ApplyTurn(new RelationshipDelta(Tension: 4), -2, "서운함", "sad", "다툼", vocab);
    AssertTest(rocked.Flags.OnTheRocks && !rocked.Flags.BrokenUp, "애착 형성 후 tension>75 진입 시 OnTheRocks 경고 상태");

    var broken = rocked.ApplyTurn(new RelationshipDelta(Affection: -2, Tension: 4), -3, "화남", "angry", "악화", vocab, isHostile: true);
    AssertTest(broken.Flags.BrokenUp && broken.Flags.BreakupCount == 1, "OnTheRocks 중 악화 시 BrokenUp 전환 및 breakupCount=1");

    // Reconcile when warmth >= 50 + 5(scar) and tension <= 35
    var reconciled = broken with { Stats = new RelationshipStats(60, 60, 60, 60, 60, 30, 34) };
    reconciled = reconciled.ApplyTurn(new RelationshipDelta(Comfort: 1), 2, "평온", "smile", "화해", vocab);
    AssertTest(!reconciled.Flags.BrokenUp && !reconciled.Flags.OnTheRocks && reconciled.Flags.BreakupCount == 1,
        "충분한 회복 시 재결합(BrokenUp=false) 및 흉터(breakupCount=1) 유지");

    // Scar lowers tensionCeil from 75 -> 70: tension 71 now triggers OnTheRocks
    var scarred = reconciled with { Stats = reconciled.Stats with { Tension = 67 } };
    scarred = scarred.ApplyTurn(new RelationshipDelta(Tension: 4), -1, "경계", "sad", "재갈등", vocab);
    AssertTest(scarred.Flags.OnTheRocks, "흉터 적용으로 낮아진 tensionCeil(70)에서 재차 OnTheRocks 진입");

    // 회귀: 옛 판정기는 모든 발화에 engagement=-3 을 내 OnTheRocks 중 어떤 말이든 즉시 결별시켰음. 일상 반응은 결별시키지 않아야 함
    var daily = vocab.FindReaction("일상")!;
    var calm = rocked.ApplyTurn(daily.Delta, daily.Engagement, daily.Emotion, daily.Expression, daily.Key, vocab, isHostile: false);
    AssertTest(calm.Flags.OnTheRocks && !calm.Flags.BrokenUp, "OnTheRocks 중 일상 발화는 결별로 넘어가지 않음");

    // 회귀: 애착 전에 쌓인 tension(90)이 칭찬으로 애착 임계를 처음 넘는 턴에 즉시 결별시켰음 → 위기까지만
    var praise = vocab.FindReaction("칭찬")!;
    var crossed = (s0 with { Stats = new RelationshipStats(44, 44, 44, 44, 44, 10, 90) })
        .ApplyTurn(praise.Delta, praise.Engagement, praise.Emotion, praise.Expression, praise.Key, vocab);
    AssertTest(crossed.Flags.EverAttached && crossed.Flags.OnTheRocks && !crossed.Flags.BrokenUp,
        "칭찬으로 애착 임계를 처음 넘는 턴은 쌓인 tension 이 높아도 결별 없이 위기(OnTheRocks)까지만");
    var hostileReaction = vocab.FindReaction("적대")!;
    var cata = (attached with { Stats = attached.Stats with { Tension = 86 } }).ApplyTurn(hostileReaction.Delta, hostileReaction.Engagement,
        hostileReaction.Emotion, hostileReaction.Expression, hostileReaction.Key, vocab, isHostile: true);
    AssertTest(cata.Flags.BrokenUp && cata.Flags.BreakupCount == 1, "애착 후 tension 이 결별 한계(75+12)를 넘기는 적대 발화는 즉시 결별");

    // 결별 중 긍정 발화: 감정·어조가 결별 상태와 모순되지 않음 (예전: 감정=설렘 | 표정=슬픔 | 어조=깊은 애정…, 냉담)
    var love = vocab.FindReaction("호감표현")!;
    var brokenLove = broken.ApplyTurn(love.Delta, love.Engagement, love.Emotion, love.Expression, love.Key, vocab);
    var brokenPrompt = brokenLove.FormatPromptState(vocab);
    AssertTest(brokenLove.Flags.BrokenUp && brokenLove.Emotion == "서운함" && brokenLove.Expression == "sad"
        && brokenPrompt.EndsWith($"| 어조={vocab.BrokenUpToneHint}"),
        $"결별 중 호감 표현: 감정=서운함, 표정=sad, 어조=결별 힌트만: {brokenPrompt}");

    // 판정 결합 규칙 (규칙 신호 vs LLM 분류)
    var judgeOnly = new PreTurnJudge(new HttpClient(), vocab);
    AssertTest(judgeOnly.Prescreen("미안한데 꺼져")?.Key == "적대" && judgeOnly.Prescreen("선물 가져왔어")?.Key == "선물"
        && judgeOnly.Prescreen("오늘 날씨 좋다") is null, "규칙 프리스크린: 부정 우선(미안한데 꺼져=적대), 선물, 무매치");
    AssertTest(judgeOnly.Prescreen("내가 바보였어, 정말 미안해")?.Key == "사과"
        && judgeOnly.Prescreen("오늘 회사에서 진짜 짜증 나는 일 있었어") is null
        && judgeOnly.Prescreen("아 배고파 죽어") is null
        && judgeOnly.Prescreen("핸드폰이 꺼져 버렸어") is null
        && judgeOnly.Prescreen("넌 정말 쓸모없어")?.Key == "적대"
        && judgeOnly.Prescreen("넌 쓸모없지 않아")?.Key is null,
        "적대 규칙은 직접적 욕설·명령만 (하소연·자기비하 사과·'배고파 죽어'·'꺼져 버렸어'·부정문은 무매치)");
    // '너+욕설' 은 문장 끝 서술어일 때만: 그 말을 인용한 사과·위로가 적대(위기 중이면 결별)로 가지 않게
    AssertTest(judgeOnly.Prescreen("너는 병신이야")?.Key == "적대"
        && judgeOnly.Prescreen("너 멍청하다고 한 거 미안해")?.Key == "사과"
        && judgeOnly.Prescreen("누가 너 멍청하대? 내가 혼내줄게") is null
        && judgeOnly.Prescreen("너 쓸모없는 걱정 좀 그만해, 다 잘될 거야") is null
        && judgeOnly.Prescreen("니가 쓸모없다고 생각한 적 한 번도 없어") is null,
        "'너+욕설' 규칙은 문장 끝 욕설만 (인용한 사과·위로·편들기는 무매치)");
    var d1 = judgeOnly.Decide(vocab.FindReaction("사과"), vocab.FindReaction("무시")!, "서운함", "sad");
    AssertTest(d1.Category == "무시" && d1.Note == "무시", "긍정 규칙(사과)은 LLM 의 부정 판정(무시)을 뒤집지 않음 ('미안하다고 하면 다야?')");
    var d5 = judgeOnly.Decide(vocab.FindReaction("적대"), vocab.FindReaction("사과")!, "평온", "shy");
    AssertTest(d5.Category == "적대" && d5.Note == "적대 (규칙)" && d5.IsHostile && d5.Emotion == "화남",
        "부정 규칙(적대)이 LLM 분류보다 부정적이면 규칙 우선 ('미안한데 꺼져')");
    var d2 = judgeOnly.Decide(null, vocab.FindReaction("선물")!, "평온", "neutral");
    AssertTest(d2.Emotion == "고마움" && d2.Expression == "smile" && d2.Delta.Affection > 0, "LLM 이 기본 감정·표정을 내면 반응표 기본값(선물=고마움/smile)");
    var d3 = judgeOnly.Decide(null, vocab.FindReaction("무시")!, "기쁨", "smile");
    AssertTest(d3.Emotion == "서운함" && d3.Expression == "sad" && !d3.IsHostile, "부정 반응에 붙은 긍정 감정·표정은 반응표 값으로 교체");
    var d4 = judgeOnly.Decide(null, vocab.FindReaction("위로")!, "걱정", "sad");
    AssertTest(d4.Emotion == "걱정" && d4.Expression == "sad" && d4.Note == "위로", "긍정 반응의 LLM 감정(걱정/sad)은 유지, note=분류");
    AssertTest(judgeOnly.Parse("{\"category\":\"없는분류\",\"emotion\":\"기쁨\",\"expression\":\"smile\"}") is null
        && judgeOnly.Parse("<think>x</think>{\"category\":\"칭찬\",\"emotion\":\"이상한값\",\"expression\":\"??\"}") is { Reaction.Key: "칭찬", Emotion: "평온", Expression: "neutral" },
        "판정 JSON 파싱: 모르는 분류는 무효, 모르는 감정·표정은 기본값");

    // 4. Prompt format & no-number invariant
    var promptPlain = sClamped.FormatPromptState(vocab);
    AssertTest(promptPlain.StartsWith("[상태] 버전=v1 | 관계=처음 만난 사이 | 감정=기쁨 | 표정=미소 | 어조="),
        $"표준 [상태] 문자열 포맷 확인: {promptPlain}");
    var promptAfterVersion = promptPlain.Replace("버전=v1", "");
    AssertTest(!promptAfterVersion.Any(char.IsDigit), "프롬프트 [상태] 문자열에 스탯 숫자 비노출");
    var promptTense = (s0 with { Stats = s0.Stats with { Tension = 65 } }).FormatPromptState(vocab);
    AssertTest(promptTense.Contains(vocab.TensionToneHint), "긴장>=60 일 때 어조 힌트 자동 결합");

    // 5. Atomic JSON persistence, UTF-8 Korean readability, live external edit reload, and Pre-Reply Stub tests
    var tmpDir = Path.Combine(Path.GetTempPath(), $"exachat-emote-{Guid.NewGuid():N}");
    Directory.CreateDirectory(tmpDir);
    try
    {
        var jsonPath = Path.Combine(tmpDir, "라비.json");
        var stub = new StubLlmHandler();
        using var stubHttp = new HttpClient(stub) { BaseAddress = new Uri("http://127.0.0.1:18080/") };

        var client = new ExaChatClient(stubHttp, "SYS_CARD") { Temperature = 0, MaxTokens = 48 };
        var judge = new PreTurnJudge(stubHttp, vocab) { Timeout = TimeSpan.FromSeconds(5) };
        using var session = new EmoteChatSession(client, judge, "라비", "v1", jsonPath, vocab);

        var initialDisk = File.ReadAllText(jsonPath, Encoding.UTF8);
        AssertTest(initialDisk.Contains("처음 만난 사이") && !initialDisk.Contains(@"\u"), "초기 JSON 저장 UTF-8 한글 가독성 (이스케이프 없음)");

        // 5a. Normal Pre-Reply turn order & KV cache preservation
        var eventOrder = new List<string>();
        session.StateUpdated += snap => eventOrder.Add($"state:{snap.Expression.Key}:{snap.State.Emotion}");

        stub.NextJudgeStatus = HttpStatusCode.OK;
        stub.NextJudgeContent =
            "<think>유저가 반갑게 인사함</think>\n```json\n" +
            "{\"category\":\"호감표현\",\"emotion\":\"설렘\",\"expression\":\"smile\"}\n" +
            "```";
        stub.NextReplyChunks = new[] { "어머, ", "반가워요 마스터!" };

        var streamed = new StringBuilder();
        await foreach (var delta in session.StreamTurnAsync("오늘 반가웠어!"))
        {
            eventOrder.Add($"delta:{delta}");
            streamed.Append(delta);
        }

        AssertTest(eventOrder.Count >= 2 && eventOrder[0] == "state:smile:설렘" && eventOrder[1].StartsWith("delta:"),
            "Pre-Reply 판정 및 StateUpdated 가 첫 대사 스트리밍 델타보다 먼저 실행됨");
        AssertTest(streamed.ToString() == "어머, 반가워요 마스터!", $"스트리밍 대사 수신 확인: {streamed}");

        var judgeReq = stub.LastJudgeRequest!;
        var replyReq = stub.LastReplyRequest!;
        var judgeSchema = judgeReq["response_format"]?["json_schema"]?["schema"];
        var judgeMsgs = judgeReq["messages"]!.AsArray();
        AssertTest(judgeReq["stream"]?.GetValue<bool>() == false
            && judgeReq["response_format"]?["type"]?.GetValue<string>() == "json_schema"
            && judgeSchema?["properties"]?["category"]?["enum"]?.AsArray().Count == vocab.Reactions.Count
            && judgeSchema?["properties"]?.AsObject().Count == 3
            && Math.Abs((judgeReq["temperature"]?.GetValue<double>() ?? -1) - 0) < 0.001
            && judgeMsgs.Count == 1 + 2 * vocab.Reactions.Count + 1
            && judgeMsgs[^1]!["content"]!.GetValue<string>().EndsWith("플레이어: 오늘 반가웠어!"),
            "PreTurnJudge 요청: 분류 스키마(category/emotion/expression), temperature=0, 반응표 소수 예시 + 이번 발화");
        var replyMsgs = replyReq["messages"]!.AsArray();
        AssertTest(replyMsgs[0]!["content"]!.GetValue<string>() == "SYS_CARD"
            && replyMsgs[^1]!["content"]!.GetValue<string>().StartsWith("[상태] 버전=v1 | 관계=처음 만난 사이 | 감정=설렘 | 표정=미소")
            && replyMsgs[^1]!["content"]!.GetValue<string>().EndsWith("플레이어: 오늘 반가웠어!"),
            "본 응답 요청의 system 카드 불변 및 마지막 user 턴 [상태] + 플레이어 접두어 주입");

        var savedObj = JsonNode.Parse(File.ReadAllText(jsonPath, Encoding.UTF8))!.AsObject();
        AssertTest(savedObj["turnCount"]!.GetValue<int>() == 1
            && savedObj["emotion"]!.GetValue<string>() == "설렘"
            && savedObj["expression"]!.GetValue<string>() == "smile",
            "턴 종료 후 JSON 파일(turnCount=1, emotion=설렘, expression=smile) 영속 확인");

        // 5b. External manual JSON edit reload (even within same millisecond)
        var editedStats = savedObj["stats"]!.AsObject();
        editedStats["affection"] = 90;
        editedStats["trust"] = 90;
        editedStats["chemistry"] = 90;
        editedStats["comfort"] = 90;
        editedStats["respect"] = 90;
        File.WriteAllText(jsonPath, savedObj.ToJsonString(), new UTF8Encoding(false));

        stub.NextJudgeContent =
            "{\"category\":\"일상\",\"emotion\":\"기쁨\",\"expression\":\"blush\"}";
        var afterExternalEdit = await session.SendTurnAsync("오랜만이야");
        AssertTest(afterExternalEdit.Snapshot.Stage.Key == "sweethearts" && afterExternalEdit.Snapshot.State.Warmth >= 82,
            $"외부 JSON 수동 편집 후 즉시 재계산 반영 (stage={afterExternalEdit.Snapshot.Stage.Key}, warmth={afterExternalEdit.Snapshot.State.Warmth:F1})");

        // 5c. Sycophantic LLM vs hostility floor override
        stub.NextJudgeContent =
            "{\"category\":\"칭찬\",\"emotion\":\"기쁨\",\"expression\":\"smile\"}";
        int tensionBefore = afterExternalEdit.Snapshot.State.Stats.Tension;
        var hostileResult = await session.SendTurnAsync("너 진짜 귀찮게 굴지 마");
        AssertTest(hostileResult.Snapshot.State.Stats.Tension == tensionBefore + 6
            && hostileResult.Snapshot.State.Emotion == "화남"
            && hostileResult.Snapshot.Expression.Key == "angry"
            && hostileResult.Snapshot.State.Flags.Offended
            && hostileResult.Snapshot.Judge is { Category: "적대", Note: "적대 (규칙)" },
            "적대 발화 시 아첨성 LLM 분류(칭찬)를 규칙(적대)이 덮어씀");

        // 5d. Judge HTTP 500 & invalid JSON fail-safe
        stub.NextJudgeStatus = HttpStatusCode.InternalServerError;
        var err500Result = await session.SendTurnAsync("미안해 아까는 심했어");
        AssertTest(err500Result.Snapshot.Judge is { LlmUsed: false, Category: "사과" }
            && err500Result.Snapshot.State.Stats.Tension == tensionBefore + 6 - 4
            && err500Result.Reply == "어머, 반가워요 마스터!",
            "Judge HTTP 500 실패 시 규칙(사과, 긴장 -4) 폴백 및 정상 응답 스트리밍");

        stub.NextJudgeStatus = HttpStatusCode.OK;
        stub.NextJudgeContent = "not valid json at all";
        var badJsonResult = await session.SendTurnAsync("오늘 실험 어땠어?");
        AssertTest(badJsonResult.Snapshot.Judge is { LlmUsed: false, Category: null }
            && badJsonResult.Snapshot.State.Stats == err500Result.Snapshot.State.Stats
            && badJsonResult.Reply == "어머, 반가워요 마스터!",
            "Judge 잘못된 JSON + 규칙 무매치 시 상태 변화 없이 폴백 및 정상 응답 스트리밍");

        // 5e. 판정(최대 5초) 도중 게임이 고친 JSON 이 이번 턴 저장에 덮여 사라지지 않음
        stub.NextJudgeContent = "{\"category\":\"일상\",\"emotion\":\"평온\",\"expression\":\"neutral\"}";
        stub.OnNextJudge = () =>
        {
            var o = JsonNode.Parse(File.ReadAllText(jsonPath, Encoding.UTF8))!.AsObject();
            o["stats"]!["curiosity"] = 77;
            File.WriteAllText(jsonPath, o.ToJsonString(), new UTF8Encoding(false));
        };
        var duringJudge = await session.SendTurnAsync("오늘 뭐 했어?");
        AssertTest(duringJudge.Snapshot.State.Stats.Curiosity == 78,
            $"판정 중 외부 편집(curiosity=77) 유지 + 일상 +1 (curiosity={duringJudge.Snapshot.State.Stats.Curiosity})");

        // 5f. 게임 이벤트 델타는 판정용 턴당 상한(±4)으로 깎이지 않음
        int affBefore = session.CurrentState.Stats.Affection;
        var evt = await session.ApplyExternalEventAsync(new RelationshipDelta(Affection: -30), note: "이벤트");
        AssertTest(evt.State.Stats.Affection == Math.Max(vocab.StatMin, affBefore - 30),
            $"외부 이벤트 affection -30 그대로 적용 ({affBefore} → {evt.State.Stats.Affection})");

        // 5g. 저장 실패(게임이 파일을 열고 있음) 시 메모리 상태 그대로, 임시 파일 남지 않음
        if (OperatingSystem.IsWindows())
        {
            var beforeFail = session.CurrentState;
            bool saveFailed = false;
            stub.NextJudgeContent = "{\"category\":\"칭찬\",\"emotion\":\"기쁨\",\"expression\":\"smile\"}";
            using (new FileStream(jsonPath, FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                try { await session.SendTurnAsync("너 정말 잘했어"); }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { saveFailed = true; }
            }
            AssertTest(saveFailed && session.CurrentState == beforeFail && Directory.GetFiles(tmpDir, "*.tmp").Length == 0,
                "저장 실패 턴: 예외 전달, 메모리 상태 미변경, .tmp 정리");
        }

        // 6. ExaChatClient LoRA field & ChatModelHost.BuildServerArguments
        var loraClient = new ExaChatClient(stubHttp, "SYS");
        using var noLoraReq = loraClient.BuildRequest("안녕");
        var noLoraJson = JsonNode.Parse(await noLoraReq.Content!.ReadAsStringAsync())!.AsObject();
        AssertTest(!noLoraJson.ContainsKey("lora"), "LoraId=null 이면 요청 JSON 에 lora 필드 생략");

        loraClient.LoraId = 2;
        loraClient.LoraScale = 1.0;
        using var withLoraReq = loraClient.BuildRequest("안녕");
        var withLoraJson = JsonNode.Parse(await withLoraReq.Content!.ReadAsStringAsync())!.AsObject();
        AssertTest(withLoraJson["lora"]?[0]?["id"]?.GetValue<int>() == 2
            && Math.Abs((withLoraJson["lora"]?[0]?["scale"]?.GetValue<double>() ?? 0) - 1.0) < 0.001,
            "LoraId=2 설정 시 요청 JSON 에 lora=[{id:2,scale:1}] 포함");

        var hostArgs = ChatModelHost.BuildServerArguments(
            new ChatModelHost.Options(@"C:\app\bin\llama-server.exe", @"C:\app\models\base.gguf")
            {
                CacheRamMb = 2048,
                LoraAdapters = new[] { @"C:\app\lora\rabi_v1.gguf", @"C:\app\lora\rabi_v2.gguf" },
            },
            @"C:\app\models\base.gguf",
            8080,
            @"C:\app\bin");
        int cacheIdx = hostArgs.IndexOf("--cache-ram");
        int loraIdx = hostArgs.IndexOf("--lora-scaled");
        AssertTest(cacheIdx >= 0 && hostArgs[cacheIdx + 1] == "2048"
            && loraIdx >= 0 && hostArgs[loraIdx + 1] == "../lora/rabi_v1.gguf:0,../lora/rabi_v2.gguf:0",
            $"ChatModelHost --cache-ram 및 --lora-scaled 상대경로 생성: {(loraIdx >= 0 ? hostArgs[loraIdx + 1] : "")}");

        // 상대 경로 LoRA 는 ModelPath 처럼 앱 현재 폴더 기준 (예전: 엔진 폴더 기준으로 그대로 넘겨 서버 기동 실패)
        var relArgs = ChatModelHost.BuildServerArguments(
            new ChatModelHost.Options("engine/llama-server.exe", "models/base.gguf") { LoraAdapters = new[] { "lora/rabi_v1.gguf" } },
            Path.GetFullPath("models/base.gguf"), 8080, Path.GetFullPath("engine"));
        int relIdx = relArgs.IndexOf("--lora-scaled");
        AssertTest(relIdx >= 0 && relArgs[relIdx + 1] == "../lora/rabi_v1.gguf:0",
            $"상대 경로 LoRA 를 앱 폴더 기준으로 풀어 엔진 폴더 기준 상대 경로로 전달: {(relIdx >= 0 ? relArgs[relIdx + 1] : "")}");

        if (OperatingSystem.IsWindows())
        {
            bool threw = false;
            try
            {
                ChatModelHost.BuildServerArguments(
                    new ChatModelHost.Options(@"C:\app\bin\llama-server.exe", @"C:\app\models\base.gguf")
                    {
                        LoraAdapters = new[] { @"Z:\other\bad.gguf" },
                    },
                    @"C:\app\models\base.gguf",
                    8080,
                    @"C:\app\bin");
            }
            catch (ArgumentException) { threw = true; }
            AssertTest(threw, "Windows 다른 드라이브 LoRA 경로에 대한 ':' 예외 방어");
        }
    }
    finally
    {
        if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
    }

    if (Environment.ExitCode == 0)
        Console.WriteLine("=== [emotetest] 전체 통과 ===");
}

static async Task EmoteLive(string[] rawArgs)
{
    var flagValues = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
    var positional = new List<string>();
    for (int i = 0; i < rawArgs.Length; i++)
    {
        if (rawArgs[i] is "--emotelive") continue;
        if (rawArgs[i].StartsWith("--") && i + 1 < rawArgs.Length && !rawArgs[i + 1].StartsWith("--"))
        {
            flagValues[rawArgs[i]] = rawArgs[i + 1];
            i++;
        }
        else if (!rawArgs[i].StartsWith("--"))
        {
            positional.Add(rawArgs[i]);
        }
    }

    int livePort = positional.Count > 0 ? int.Parse(positional[0]) : 8080;
    string cardPath = positional.Count > 1
        ? positional[1]
        : FindRepoFile(Path.Combine("moe", "cards", "라비.txt")) ?? "moe/cards/라비.txt";
    string charName = flagValues.TryGetValue("--character", out var ch) ? ch : Path.GetFileNameWithoutExtension(cardPath);
    string storyVer = flagValues.TryGetValue("--version", out var sv) ? sv : "v1";
    string jsonPath = positional.Count > 2
        ? positional[2]
        : Path.Combine(Directory.GetCurrentDirectory(), "relationships", $"{charName}.json");

    var vocab = StateVocab.LoadOrDefault(FindRepoFile(Path.Combine("moe", "format", "state_vocab.json")));
    string cardText = File.ReadAllText(cardPath, Encoding.UTF8);
    var liveHttp = ExaChatClient.CreateHttpClient(livePort);

    Console.WriteLine($"[emotelive] 서버 대기 중 (127.0.0.1:{livePort}, character={charName}, json={jsonPath})...");
    for (int i = 0; ; i++)
    {
        try { if ((await liveHttp.GetAsync("health")).IsSuccessStatusCode) break; } catch (HttpRequestException) { }
        if (i > 120) throw new TimeoutException("llama-server 가 준비되지 않음");
        await Task.Delay(500);
    }

    var client = new ExaChatClient(liveHttp, cardText) { MaxTokens = 96, Temperature = 0.7 };
    var judge = new PreTurnJudge(liveHttp, vocab);
    using var session = new EmoteChatSession(client, judge, charName, storyVer, jsonPath, vocab);
    var turnClock = new Stopwatch();
    session.StateUpdated += snap =>
    {
        Console.WriteLine($"[Pre-Reply {turnClock.Elapsed.TotalMilliseconds:F0}ms] 분류={snap.Judge?.Category ?? "-"} | 관계={snap.Stage.Label}(warmth={snap.State.Warmth:F1}, tension={snap.State.Stats.Tension}) | 감정={snap.State.Emotion} | 표정={snap.Expression.Key}({snap.Expression.Label}) | llm={snap.Judge?.LlmUsed}{(snap.Judge?.Error is { } e ? $" ({e})" : "")}");
    };

    async Task RunLine(string line)
    {
        turnClock.Restart();
        double firstMs = -1;
        var sb = new StringBuilder();
        await foreach (var piece in session.StreamTurnAsync(line))
        {
            if (firstMs < 0) firstMs = turnClock.Elapsed.TotalMilliseconds;
            sb.Append(piece);
        }
        var t = client.LastTimings;
        Console.WriteLine($"{charName}: {sb.ToString().Trim()}");
        // 캐시 재사용이 system 카드보다 길면 판정 호출 뒤에도 메인 대화 KV 가 복원된 것 (단일 슬롯 + --cache-ram)
        Console.WriteLine($"    (첫 토큰 {firstMs:F0}ms · 본 응답 캐시 재사용 {t?.CacheN} / 새로 처리 {t?.PromptN})");
    }

    if (flagValues.TryGetValue("--turns", out var scripted))
    {
        foreach (var t in scripted.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            Console.WriteLine($"플레이어: {t}");
            await RunLine(t);
        }
    }
    else
    {
        Console.WriteLine("대화를 입력하세요 (빈 줄 또는 /exit 종료):");
        while (true)
        {
            Console.Write("플레이어: ");
            var line = Console.ReadLine();
            if (string.IsNullOrWhiteSpace(line) || line.Trim() is "/exit" or "/quit") break;
            await RunLine(line.Trim());
        }
    }

    Console.WriteLine($"[저장 완료] {jsonPath}");
}

sealed class StubLlmHandler : HttpMessageHandler
{
    public HttpStatusCode NextJudgeStatus { get; set; } = HttpStatusCode.OK;
    public string NextJudgeContent { get; set; } = "{}";
    public string[] NextReplyChunks { get; set; } = { "네!" };
    public JsonObject? LastJudgeRequest { get; private set; }
    public JsonObject? LastReplyRequest { get; private set; }
    /// <summary>판정 요청을 받는 순간 한 번 실행 (판정 중 게임이 JSON 을 고치는 상황 재현용).</summary>
    public Action? OnNextJudge { get; set; }

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        var raw = request.Content is not null ? await request.Content.ReadAsStringAsync(cancellationToken) : "{}";
        var body = JsonNode.Parse(raw)!.AsObject();
        bool stream = body["stream"]?.GetValue<bool>() ?? false;

        if (!stream)
        {
            LastJudgeRequest = body;
            var hook = OnNextJudge;
            OnNextJudge = null;
            hook?.Invoke();
            if (NextJudgeStatus != HttpStatusCode.OK)
                return new HttpResponseMessage(NextJudgeStatus) { Content = new StringContent("error", Encoding.UTF8, "text/plain") };

            var resp = new JsonObject
            {
                ["choices"] = new JsonArray(
                    new JsonObject
                    {
                        ["message"] = new JsonObject { ["content"] = NextJudgeContent },
                    }),
            };
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(resp.ToJsonString(), Encoding.UTF8, "application/json"),
            };
        }

        LastReplyRequest = body;
        var sse = new StringBuilder();
        foreach (var piece in NextReplyChunks)
        {
            var chunk = new JsonObject
            {
                ["choices"] = new JsonArray(
                    new JsonObject
                    {
                        ["delta"] = new JsonObject { ["content"] = piece },
                    }),
            };
            sse.Append("data: ").Append(chunk.ToJsonString()).Append("\n\n");
        }
        var endChunk = new JsonObject
        {
            ["choices"] = new JsonArray(
                new JsonObject
                {
                    ["delta"] = new JsonObject(),
                    ["finish_reason"] = "stop",
                }),
            ["timings"] = new JsonObject
            {
                ["cache_n"] = 120,
                ["prompt_n"] = 24,
                ["prompt_ms"] = 15.5,
                ["predicted_n"] = 8,
                ["predicted_ms"] = 80.0,
                ["predicted_per_second"] = 100.0,
            },
        };
        sse.Append("data: ").Append(endChunk.ToJsonString()).Append("\n\n");
        sse.Append("data: [DONE]\n\n");

        return new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(sse.ToString(), Encoding.UTF8, "text/event-stream"),
        };
    }
}
