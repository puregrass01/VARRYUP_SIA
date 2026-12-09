"""P0b 실행 실험: 원본 Kanana Q4_K_M + exa LoRA GGUF 로 실행 중 LoRA 동작·속도·VRAM 측정.
usage: python -X utf8 bench/p0b_spike.py bench/results/<날짜>/serve   (kanana-qlora 폴더에서)
"""
import json, os, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "tools/llama-b12977-cuda/llama-server.exe"
SAVES = ROOT / "saves"
BASE = "gguf/kanana-2-3b-instruct-Q4_K_M.gguf"      # cwd=SAVES 기준 상대 경로
MERGED = "gguf/kanana-2-3b-exa-Q4_K_M.gguf"
LQ8 = "lora-gguf/exa-r32-q8_0.gguf"
LF16 = "lora-gguf/exa-r32-f16.gguf"
PORT = 8095
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SYS = (ROOT / "data/exa_system.txt").read_text(encoding="utf-8")
STORY = (ROOT / "sample/exa_story.txt").read_text(encoding="utf-8")
PROMPTS = ["안녕! 오늘 뭐 했어?", "요즘 읽는 책 있어?", "나 오늘 시험 망쳤어...", "도서관에서 제일 좋아하는 자리는 어디야?",
           "고양이 좋아해?", "비 오는 날엔 뭐 하고 싶어?", "추천해 줄 만한 소설 있어?", "너는 꿈이 뭐야?",
           "나랑 같이 공부할래?", "오늘 날씨 진짜 좋다", "우주에 대해 아는 거 있어?", "요리 잘해?",
           "친구랑 싸웠는데 어떻게 하지?", "제일 기억에 남는 책은?", "아침형이야 저녁형이야?", "음악 듣는 거 좋아해?",
           "역사 공부 재밌어?", "나 요즘 너무 피곤해", "주말에 뭐 할 거야?", "새로운 걸 배우는 비결이 뭐야?"]
R = {}


def http(path, body=None, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(o.stdout.strip().splitlines()[0])


def start(tag, args):
    log = open(OUT / f"server-{tag}.log", "w", encoding="utf-8")
    p = subprocess.Popen([str(ENGINE), "--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--no-reasoning-preserve",
                          "-c", "4096", "-np", "1", "-ngl", "99", "--no-ui", *args], cwd=SAVES, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if p.poll() is not None:
            raise RuntimeError(f"{tag}: server exited {p.returncode}, see log")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).status == 200:
                break
        except Exception:
            time.sleep(0.2)
    else:
        raise RuntimeError(f"{tag}: not ready")
    time.sleep(1)
    return p


def stop(p):
    p.kill(); p.wait(); time.sleep(2)


def chat(messages, lora=None, max_tokens=64, ignore_eos=False):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_k": 1, "seed": 1, "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": True}
    if lora is not None:
        body["lora"] = lora
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; text = []; timings = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            c = json.loads(line[6:])
            if c.get("timings"):
                timings = c["timings"]
            for ch in c.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    text.append(piece)
    return {"text": "".join(text), "ttft_ms": ttft, "t": timings}


def outputs(lora=None):
    return [chat([{"role": "system", "content": SYS}, {"role": "user", "content": q}], lora)["text"] for q in PROMPTS]


def speed(lora=None, n=5):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": "도서관 이야기를 길게 해 줘."}]
    v = [chat(msgs, lora, max_tokens=128, ignore_eos=True)["t"]["predicted_per_second"] for _ in range(n)]
    return round(statistics.median(v), 1)


def toks(s):
    return http("tokenize", {"content": s})["tokens"]


def agree(a_list, b_list):
    """greedy 출력 비교: 완전 일치 수, 앞 64토큰 중 공통 접두 비율 평균."""
    same, pref = 0, []
    for a, b in zip(a_list, b_list):
        ta, tb = toks(a)[:64], toks(b)[:64]
        k = 0
        while k < min(len(ta), len(tb)) and ta[k] == tb[k]:
            k += 1
        pref.append(k / max(1, min(len(ta), len(tb))))
        same += a == b
    return {"identical": f"{same}/{len(a_list)}", "mean_prefix_agree": round(sum(pref) / len(pref), 3)}


def logline(tag, key):
    return [l.strip() for l in (OUT / f"server-{tag}.log").read_text(encoding="utf-8", errors="replace").splitlines() if key in l]


def save():
    (OUT / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")


R["vram_idle_mib"] = vram()

# S1 원본 베이스 (LoRA 없음)
p = start("base", ["-m", BASE]); R["base"] = {"vram_mib": vram() - R["vram_idle_mib"]}
base_out = outputs(); R["base"]["tok_s"] = speed(); stop(p); save()

# S2 exa 병합 모델 (현재 서비스 중인 것)
p = start("merged", ["-m", MERGED]); R["merged"] = {"vram_mib": vram() - R["vram_idle_mib"]}
merged_out = outputs(); R["merged"]["tok_s"] = speed(); stop(p); save()

# S3 원본 + exa LoRA(q8_0 id0, f16 id1) scale 0 로드, 상대 경로
p = start("lora2", ["-m", BASE, "--lora-scaled", f"{LQ8}:0,{LF16}:0"])
R["lora2"] = {"vram_mib": vram() - R["vram_idle_mib"], "lora_list": http("lora-adapters"),
              "buffer_log": logline("lora2", "LoRA buffer")}
R["lora2"]["no_field_vs_base"] = agree(outputs(None), base_out)
R["lora2"]["scale0_vs_base"] = agree(outputs([{"id": 0, "scale": 0}]), base_out)
rt_q8 = outputs([{"id": 0, "scale": 1}]); rt_f16 = outputs([{"id": 1, "scale": 1}])
R["lora2"]["runtime_q8_vs_merged"] = agree(rt_q8, merged_out)
R["lora2"]["runtime_f16_vs_merged"] = agree(rt_f16, merged_out)
R["lora2"]["runtime_q8_vs_f16"] = agree(rt_q8, rt_f16)
R["lora2"]["runtime_q8_vs_base"] = agree(rt_q8, base_out)
R["lora2"]["tok_s_scale0"] = speed([{"id": 0, "scale": 0}])
R["lora2"]["tok_s_q8"] = speed([{"id": 0, "scale": 1}])
R["lora2"]["tok_s_f16"] = speed([{"id": 1, "scale": 1}])
R["lora2"]["sample_runtime_q8"] = rt_q8[:3]; R["lora2"]["sample_merged"] = merged_out[:3]; R["lora2"]["sample_base"] = base_out[:3]
stop(p); save()

# S4 --lora(절대 경로, 기본 scale 1) + --lora-init-without-apply: lora 필드 없는 요청은 어떻게 되나
p = start("initwo", ["-m", BASE, "--lora", str(SAVES / LQ8), "--lora-init-without-apply"])
R["init_without_apply"] = {"lora_list": http("lora-adapters")}
nf = outputs(None)
R["init_without_apply"]["no_field_vs_base"] = agree(nf, base_out)
R["init_without_apply"]["no_field_vs_runtime_q8"] = agree(nf, rt_q8)
R["init_without_apply"]["empty_list_vs_runtime_q8"] = agree(outputs([]), rt_q8)
stop(p); save()

# S5/S6 하드링크 30·90개 (모두 scale 0 상주)
links = SAVES / "lora-gguf/links"; links.mkdir(exist_ok=True)
for i in range(1, 91):
    f = links / f"h{i:03d}.gguf"
    if not f.exists():
        os.link(SAVES / LQ8, f)
long_sys = SYS + "\n\n[현재 시점] 1장\n알고 있는 일:\n" + STORY[:1800]
for n in (30, 90):
    tag = f"links{n}"
    arg = ",".join(f"lora-gguf/links/h{i:03d}.gguf:0" for i in range(1, n + 1))
    p = start(tag, ["-m", BASE, "--lora-scaled", arg, "--cache-ram", "2048"])
    d = R[tag] = {"vram_mib": vram() - R["vram_idle_mib"], "buffer_log": logline(tag, "LoRA buffer")[:2] + [f"... x{len(logline(tag, 'LoRA buffer'))}"]}
    d["tok_s_none"] = speed([{"id": 0, "scale": 0}])
    d["tok_s_1active"] = speed([{"id": 0, "scale": 1}])
    d["tok_s_3active"] = speed([{"id": i, "scale": 1 / 3} for i in range(3)])
    if n == 30:  # 단계 전환 비용
        d["long_sys_tokens"] = len(toks(long_sys))
        m1 = [{"role": "system", "content": long_sys}, {"role": "user", "content": "안녕!"}]
        seq = []
        for lid, label, msgs in [(0, "cold s1", m1), (0, "same stage, next turn", None), (1, "switch -> s2 (new)", None),
                                 (0, "back -> s1", None), (1, "again -> s2", None), (2, "switch -> s3 (new)", None)]:
            if msgs is None:
                msgs = m1 + [{"role": "assistant", "content": "안녕! 반가워."}, {"role": "user", "content": "오늘 뭐 읽었어?"}]
            r = chat(msgs, [{"id": lid, "scale": 1}], max_tokens=8)
            seq.append({"step": label, "ttft_ms": round(r["ttft_ms"] or -1, 1), "prompt_n": r["t"]["prompt_n"],
                        "cache_n": r["t"]["cache_n"], "prompt_ms": round(r["t"]["prompt_ms"], 1)})
        d["switch"] = seq
    stop(p); save()

print(json.dumps(R, ensure_ascii=False, indent=1))
