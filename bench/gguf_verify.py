"""병합 HF 모델 vs GGUF(llama.cpp) 검증: 토큰화 / 채팅 템플릿 렌더링 / 탐욕 생성 일치 / Q4 응답."""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); import paths  # noqa: E401,F401  캐시를 프로젝트 안으로
import gc
import json
import subprocess
import sys
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MERGED, BF16, Q4, SERVER = sys.argv[1:5]
PORT = 8099
system = json.loads(open("data/exa.jsonl", encoding="utf-8").readline())["messages"][0]["content"]
chats = [
    [{"role": "system", "content": system}, {"role": "user", "content": "안녕 엑사야! 오늘 뭐 했어?"}],
    [{"role": "system", "content": system}, {"role": "user", "content": "엑사야, 나 오늘 시험 망쳤어..."},
     {"role": "assistant", "content": "*걱정스러운 표정으로*\n어? 괜찮아?"}, {"role": "user", "content": "응... 수학이었어."}],
]
texts = ["안녕 엑사야! 오늘 도서관 분위기가 좋네.", "*반갑게 웃으며*\n우와~ 정말? 2026년 12월, Kanana-2 테스트!",
         "<|im_start|>user\n하이<|im_end|>\n", "ㅋㅋㅋ 진짜 대박... 😊 ①②③"]
N = 32

# ---------- 1. HF 기준값 ----------
tok = AutoTokenizer.from_pretrained(MERGED)
hf_tok = [tok.encode(t, add_special_tokens=False) for t in texts]
hf_prompts = [tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in chats]
model = AutoModelForCausalLM.from_pretrained(MERGED, dtype=torch.bfloat16, device_map="cuda").eval()
hf_gen = []
for p in hf_prompts:
    ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    out = model.generate(ids, do_sample=False, max_new_tokens=N)
    hf_gen.append((ids[0].tolist(), out[0][ids.shape[1]:].tolist()))
del model
gc.collect()
torch.cuda.empty_cache()


# ---------- llama-server 헬퍼 ----------
def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def serve(gguf):
    log = open(gguf + ".server.log", "w", encoding="utf-8")
    p = subprocess.Popen([SERVER, "-m", gguf, "--port", str(PORT), "--jinja", "-c", "4096", "--no-reasoning-preserve"],
                         stdout=log, stderr=log)
    for _ in range(300):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    return p
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit(f"llama-server 종료됨: {gguf}.server.log 확인")
        time.sleep(1)
    sys.exit("llama-server 기동 시간 초과")


def greedy(ids):
    r = post("/completion", {"prompt": ids, "n_predict": N, "temperature": 0, "top_k": 1, "cache_prompt": False, "return_tokens": True})
    return r["tokens"]


def match_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---------- 2. bf16 GGUF ----------
srv = serve(BF16)
try:
    tk = [post("/tokenize", {"content": t, "add_special": False, "parse_special": True})["tokens"] for t in texts]
    print(f"[토큰화] HF와 동일 {sum(a == b for a, b in zip(tk, hf_tok))}/{len(texts)}")
    for t, a, b in zip(texts, tk, hf_tok):
        if a != b:
            print("   불일치:", repr(t), a[:12], b[:12])
    rendered = []
    for c in chats:
        try:
            rendered.append(post("/apply-template", {"messages": c})["prompt"])
        except Exception as e:
            rendered.append(f"ERROR {e}")
    print(f"[템플릿] llama.cpp(--jinja) 렌더링이 HF와 동일 {sum(a == b for a, b in zip(rendered, hf_prompts))}/{len(chats)}")
    for a, b in zip(rendered, hf_prompts):
        if a != b:
            print("   llama:", repr(a[-160:]))
            print("   HF   :", repr(b[-160:]))
    for i, (ids, ref) in enumerate(hf_gen):
        g = greedy(ids)
        print(f"[탐욕 생성 bf16] 대화{i + 1}: 앞 {match_len(g, ref)}/{N} 토큰 일치")
finally:
    srv.terminate()
    srv.wait()

# ---------- 3. Q4_K_M ----------
srv = serve(Q4)
try:
    for i, (ids, ref) in enumerate(hf_gen):
        print(f"[탐욕 생성 Q4_K_M] 대화{i + 1}: 앞 {match_len(greedy(ids), ref)}/{N} 토큰 일치 (양자화라 완전 일치는 기대 안 함)")
    for c in chats:
        r = post("/v1/chat/completions", {"messages": c, "max_tokens": 160, "temperature": 0.7, "seed": 1})
        print(f"\n### {c[-1]['content']}\n[Q4_K_M 응답] {r['choices'][0]['message']['content'].strip()}")
finally:
    srv.terminate()
    srv.wait()
