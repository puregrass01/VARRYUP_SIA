// 측정·검증용: dotnet ExaChat.dll [port] [system 파일] [--warmup | --selftest | --ctxtest]
//   기본       연결 지연 / 3턴 대화 캐시 on·off 측정
//   --selftest 기록 정리 후 캐시 유지, 스트림 중간 중단 후 다음 턴 지연, 시간 제한 예외 (서버 -c 4096)
//   --ctxtest  컨텍스트 초과 시 자동 복구 (서버를 -c 512 로 띄워서 실행)
//   host <엔진.exe> <모델.gguf> <system 파일>   엔진 실행 관리 검증 (ChatModelHost 가 직접 띄움)
using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;
using ExaChat;

Console.OutputEncoding = Encoding.UTF8;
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
