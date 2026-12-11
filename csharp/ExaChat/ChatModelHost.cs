// 로컬 챗봇 모델 실행 관리: 대화할 때만 추론 엔진(llama.cpp 의 llama-server.exe)을 띄워 지정한 GGUF 모델 하나만 서비스.
// .NET 8+ / Windows. 외부 패키지 없음.
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace ExaChat;

/// <summary>
/// 첫 대화 때 엔진 프로세스를 띄우고(<see cref="EnsureStartedAsync"/>), 앱 종료 시 함께 끈다.
/// - 대화가 <see cref="Options.IdleSleepSeconds"/> 동안 없으면 엔진이 모델을 메모리(VRAM)에서 내리고, 다음 요청에 다시 올림
/// - 앱이 비정상 종료돼도 Windows Job 객체가 엔진을 함께 종료 (GPU 메모리·포트를 잡은 채 남지 않음)
/// - 엔진이 죽으면 다음 EnsureStartedAsync 가 같은 포트·키로 다시 띄움 → <see cref="Http"/> 와 기존 ExaChatClient 를 그대로 사용
/// 사용: 대화 턴마다 먼저 <c>await host.EnsureStartedAsync()</c> (준비돼 있으면 즉시 반환).
/// </summary>
public sealed class ChatModelHost : IAsyncDisposable
{
    public sealed record Options(string EnginePath, string ModelPath)
    {
        public int ContextSize { get; init; } = 4096;
        /// <summary>true: 전 레이어 GPU (CUDA 빌드 필요). false: CPU.</summary>
        public bool UseGpu { get; init; } = true;
        /// <summary>요청이 없을 때 모델을 메모리에서 내리기까지의 초 (1 이상). -1 이면 항상 올려 둠.</summary>
        public int IdleSleepSeconds { get; init; } = 300;
        /// <summary>프로세스 시작부터 모델 로딩 완료까지의 상한.</summary>
        public TimeSpan StartTimeout { get; init; } = TimeSpan.FromMinutes(2);
        /// <summary>엔진 로그를 남길 파일 (null 이면 최근 줄만 메모리에 보관).</summary>
        public string? LogPath { get; init; }
        /// <summary>프롬프트 캐시 메모리 상한(MiB). null 이면 llama-server 기본값 사용.</summary>
        public int? CacheRamMb { get; init; }
        /// <summary>기동 시 scale 0 으로 등록할 LoRA 어댑터 경로 목록 (--lora-scaled).</summary>
        public IReadOnlyList<string>? LoraAdapters { get; init; }
    }

    readonly Options _options;
    readonly string _modelFullPath;
    readonly SemaphoreSlim _gate = new(1, 1);
    readonly Queue<string> _recentLog = new();   // 시작 실패 시 원인 표시용 최근 로그
    readonly object _logLock = new();
    readonly string _apiKey = Convert.ToHexString(RandomNumberGenerator.GetBytes(16)); // 실행마다 새 키: 다른 프로그램·웹페이지 접근 차단
    int _port;
    Process? _proc;
    volatile bool _ready;                        // 모델 로딩까지 끝났을 때만 true
    StreamWriter? _logFile;

    /// <summary>엔진 접속용 HttpClient. 첫 <see cref="EnsureStartedAsync"/> 이후 사용 가능, 재시작해도 그대로 유효.</summary>
    public HttpClient Http { get; private set; } = null!;
    /// <summary>엔진이 떠 있고 모델 로딩까지 끝난 상태.</summary>
    public bool IsRunning => _ready && _proc is { HasExited: false };
    /// <summary>현재 엔진 프로세스 ID (진단용). 떠 있지 않으면 null.</summary>
    public int? ProcessId => _proc is { HasExited: false } p ? p.Id : null;

    public ChatModelHost(Options options)
    {
        _options = options;
        if (!File.Exists(options.EnginePath)) throw new FileNotFoundException("추론 엔진 실행 파일이 없음", options.EnginePath);
        if (!File.Exists(options.ModelPath)) throw new FileNotFoundException("모델(GGUF) 파일이 없음", options.ModelPath);
        foreach (var lora in options.LoraAdapters ?? Array.Empty<string>())
            if (!string.IsNullOrWhiteSpace(lora) && !File.Exists(lora)) throw new FileNotFoundException("LoRA(GGUF) 파일이 없음", lora);
        if (options.IdleSleepSeconds is 0 or < -1)  // 엔진이 0 을 거부해 아예 시작되지 않음
            throw new ArgumentOutOfRangeException(nameof(options), "IdleSleepSeconds 는 -1(끔) 또는 1 이상");
        _modelFullPath = Path.GetFullPath(options.ModelPath);
    }

    /// <summary>엔진이 준비돼 있지 않으면 띄우고 모델 로딩까지 기다림. 준비돼 있으면 즉시 반환.</summary>
    public async Task EnsureStartedAsync(CancellationToken ct = default)
    {
        if (IsRunning) return;
        await _gate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            if (IsRunning) return;
            if (Http is null)
            {
                _port = FreeLoopbackPort();
                Http = ExaChatClient.CreateHttpClient(_port, _apiKey);
            }
            await StopProcessAsync().ConfigureAwait(false);  // 죽었거나 반쯤 뜬 이전 프로세스 정리
            try
            {
                StartProcess();
                await WaitUntilReadyAsync(ct).ConfigureAwait(false);
                _ready = true;
            }
            catch
            {
                // 시간 초과·취소·시작 실패: 로딩 중인 프로세스를 남기지 않음 (포트도 비운 뒤 다음 시도)
                await StopProcessAsync().ConfigureAwait(false);
                throw;
            }
        }
        finally { _gate.Release(); }
    }

    /// <summary>엔진 종료 (대화 화면을 닫을 때 등). 다음 EnsureStartedAsync 로 다시 띄울 수 있음.</summary>
    public async Task StopAsync()
    {
        await _gate.WaitAsync().ConfigureAwait(false);
        try { await StopProcessAsync().ConfigureAwait(false); }
        finally { _gate.Release(); }
    }

    public async ValueTask DisposeAsync()
    {
        await StopAsync().ConfigureAwait(false);
        Http?.Dispose();
        _gate.Dispose();
    }

    void StartProcess()
    {
        var workingDirectory = Path.GetDirectoryName(Path.GetFullPath(_options.EnginePath))!; // 엔진 DLL(ggml, CUDA) 위치
        var psi = new ProcessStartInfo(_options.EnginePath)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,             // 기본(cp949)으로 읽으면 한글 로그가 깨짐
            StandardErrorEncoding = Encoding.UTF8,
            WorkingDirectory = workingDirectory,
        };
        foreach (var arg in BuildServerArguments(_options, _modelFullPath, _port, workingDirectory))
            psi.ArgumentList.Add(arg);
        psi.Environment["LLAMA_API_KEY"] = _apiKey;             // 명령줄 대신 환경 변수: 다른 프로세스에 키가 보이지 않음

        lock (_logLock)
        {
            _recentLog.Clear();
            if (_options.LogPath is not null)
                _logFile = new StreamWriter(_options.LogPath, append: true) { AutoFlush = true };
        }

        var p = new Process { StartInfo = psi };
        p.OutputDataReceived += (_, e) => Log(e.Data);
        p.ErrorDataReceived += (_, e) => Log(e.Data);
        if (!p.Start()) throw new InvalidOperationException("추론 엔진을 시작하지 못함");
        _proc = p;                                              // 이후 실패는 호출 측이 StopProcessAsync 로 정리
        KillOnExitJob.Add(p);                                   // 앱이 죽으면 엔진도 같이 종료
        p.BeginOutputReadLine();                                // 출력을 계속 비워야 파이프가 차서 엔진이 멈추지 않음
        p.BeginErrorReadLine();
    }

    internal static List<string> BuildServerArguments(Options options, string modelFullPath, int port, string workingDirectory)
    {
        var args = new List<string>
        {
            "-m", modelFullPath,                               // 이 모델 하나만 서비스
            "--host", "127.0.0.1", "--port", port.ToString(),
            "--jinja", "--no-reasoning-preserve",               // 학습 형식과 같은 프롬프트 (검증된 설정)
            "--override-kv", "tokenizer.ggml.add_bos_token=bool:false", // 학습(LF qwen3 템플릿)엔 BOS 없음. 없으면 매 요청 앞에 <|begin_of_text|> 1토큰이 붙음
            "-c", options.ContextSize.ToString(), "-np", "1",
            "-ngl", options.UseGpu ? "all" : "0",
            "--no-ui",                                          // 내장 웹 채팅 화면 끔: 이 앱만 모델 사용
            "--sleep-idle-seconds", options.IdleSleepSeconds.ToString(),
        };
        if (!options.UseGpu) { args.Add("--cache-reuse"); args.Add("8"); } // CPU: 직전 응답 재처리 비용 줄임
        if (options.CacheRamMb is int cacheRam)
        {
            args.Add("--cache-ram");
            args.Add(cacheRam.ToString());
        }
        if (options.LoraAdapters is { Count: > 0 } loras)
        {
            var entries = new List<string>(loras.Count);
            var wdFull = Path.GetFullPath(workingDirectory);
            foreach (var rawPath in loras)
            {
                if (string.IsNullOrWhiteSpace(rawPath)) continue;
                // ModelPath 와 같은 기준(앱 현재 폴더)으로 풀고, 서버 작업 폴더(엔진 폴더) 기준 상대 경로로 넘김
                var rel = Path.GetRelativePath(wdFull, Path.GetFullPath(rawPath)).Replace('\\', '/');
                if (rel.Contains(':'))
                    throw new ArgumentException($"--lora-scaled 상대 경로에 ':' 를 포함할 수 없음 (다른 드라이브일 수 있음): {rawPath}");
                entries.Add($"{rel}:0");
            }
            if (entries.Count > 0)
            {
                args.Add("--lora-scaled");
                args.Add(string.Join(",", entries));
            }
        }
        return args;
    }

    async Task WaitUntilReadyAsync(CancellationToken ct)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(_options.StartTimeout);
        try
        {
            while (true)
            {
                if (_proc!.HasExited)
                    throw new InvalidOperationException($"추론 엔진이 시작 중 종료됨 (exit {_proc.ExitCode}).\n{RecentLog()}");
                if (await IsOurEngineReadyAsync(cts.Token).ConfigureAwait(false)) return;
                await Task.Delay(200, cts.Token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            throw new TimeoutException($"추론 엔진이 {_options.StartTimeout.TotalSeconds:F0}초 안에 준비되지 않음.\n{RecentLog()}");
        }
    }

    /// <summary>
    /// /health(공개) 가 200 이고, 우리 키로만 열리는 /props 가 우리 모델 경로를 돌려줄 때만 준비 완료.
    /// 다른 프로그램이 같은 포트를 잡은 경우를 "준비됨"으로 오인하지 않기 위함.
    /// </summary>
    async Task<bool> IsOurEngineReadyAsync(CancellationToken ct)
    {
        try
        {
            using (var health = await Http.GetAsync("health", ct).ConfigureAwait(false)) // 로딩 중 503
                if (!health.IsSuccessStatusCode) return false;
            using var props = await Http.GetAsync("props", ct).ConfigureAwait(false);
            var path = props.IsSuccessStatusCode
                ? JsonNode.Parse(await props.Content.ReadAsStringAsync(ct).ConfigureAwait(false))?["model_path"]?.GetValue<string>()
                : null;
            if (path is not null && string.Equals(Path.GetFullPath(path), _modelFullPath, StringComparison.OrdinalIgnoreCase))
                return true;
            throw new InvalidOperationException($"포트 {_port} 에서 다른 서버가 응답함 (props {(int)props.StatusCode}, model_path={path ?? "-"})");
        }
        catch (HttpRequestException) { return false; }      // 아직 포트를 열기 전
    }

    async Task StopProcessAsync()
    {
        _ready = false;
        if (_proc is { } p)
        {
            if (!p.HasExited)
            {
                p.Kill(entireProcessTree: true);
                await p.WaitForExitAsync().ConfigureAwait(false); // 종료 완료 후 반환 → 포트를 바로 다시 쓸 수 있음
            }
            p.Dispose();
            _proc = null;
        }
        lock (_logLock) { _logFile?.Dispose(); _logFile = null; }
    }

    void Log(string? line)
    {
        if (line is null) return;
        lock (_logLock)
        {
            _recentLog.Enqueue(line);
            while (_recentLog.Count > 40) _recentLog.Dequeue();
            _logFile?.WriteLine(line);
        }
    }

    string RecentLog() { lock (_logLock) return string.Join("\n", _recentLog); }

    static int FreeLoopbackPort()
    {
        // ponytail: 포트를 고른 뒤 엔진이 열기 전까지 다른 프로그램이 가로챌 수 있음 → IsOurEngineReadyAsync 가 감지해 오류로 알림
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }

    /// <summary>
    /// "핸들이 닫히면 소속 프로세스를 모두 종료"하는 Job 객체. 핸들은 이 앱 프로세스가 끝날 때(정상·비정상 모두) OS 가 닫는다.
    /// ponytail: Process.Start 와 Add 사이의 아주 짧은 순간에 앱이 죽으면 엔진이 남을 수 있음. 막으려면 CreateProcess(CREATE_SUSPENDED) 직접 호출.
    /// </summary>
    static class KillOnExitJob
    {
        static readonly Lazy<IntPtr> Job = new(Create);

        public static void Add(Process p)
        {
            if (!AssignProcessToJobObject(Job.Value, p.Handle)) throw new Win32Exception();
        }

        static IntPtr Create()
        {
            var job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero) throw new Win32Exception();
            var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            {
                BasicLimitInformation = new JOBOBJECT_BASIC_LIMIT_INFORMATION { LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE },
            };
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, ref info, Marshal.SizeOf<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>()))
                throw new Win32Exception();
            return job; // 일부러 닫지 않음: 앱 종료 시 OS 가 닫으면서 엔진을 종료
        }

        const int JobObjectExtendedLimitInformation = 9;
        const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000;

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string? lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool SetInformationJobObject(IntPtr hJob, int infoClass, ref JOBOBJECT_EXTENDED_LIMIT_INFORMATION info, int cbInfo);

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

        [StructLayout(LayoutKind.Sequential)]
        struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct IO_COUNTERS
        {
            public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
            public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
        }
    }
}
