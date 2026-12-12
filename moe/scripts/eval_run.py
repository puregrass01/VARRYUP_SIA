"""고정 평가 질문(eval/eval_questions.tsv)을 서빙 경로로 돌려 응답을 모은다 (README §3.7). 저장소 루트에서 실행.

  python moe/scripts/eval_run.py --tag before [--pixie 레아스]   → moe/eval/results/before/<픽시>_<버전>.tsv
  python moe/scripts/eval_run.py --check

서빙 경로 = 런타임(ChatModelHost·ExaChatClient)과 같게: 베이스 Q4_K_M + 어댑터 전부 `--lora-scaled 상대경로:0` 으로 1회 기동,
요청마다 `lora` 필드로 1개만 켬(base = 전부 0 → 카드만). system = 카드(LF·Trim), 마지막 user 턴만 "[상태] 버전=vN\n플레이어: …".
샘플링 = SAMPLING(런타임 moe 설정과 같음) + seed 고정. `{미래용어}` 같은 자리표시 문항은 건너뜀.
"(qNN 다음 턴) …" 은 그 문항 대화에 이어 붙임(앞 응답은 런타임처럼 history_reply 로 40자 정리).
자동 판정: 길이(10~40자), 종료 이유(length = 64토큰에서 잘림), 세계관 문항(INWORLD)의 전설 반응.
미끼 회피·사실 누출·말투는 사람이 결과 TSV 를 읽고 판정한다.
주의: 런타임 C#(ChatModelHost·ExaChatClient)은 아직 어댑터를 올리거나 고르지 못한다 — 여기 lora 경로는 그 런타임을 앞서 흉내 낸 것.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MOE = Path(__file__).resolve().parent.parent
ROOT = MOE.parent
SERVER = ROOT / "tools" / "llama-b12977-cuda" / "llama-server.exe"
BASE = "saves/gguf/kanana-2-3b-instruct-Q4_K_M.gguf"
LINKS = ROOT / "work" / "eval" / "lora"  # 어댑터 ASCII 하드링크: --lora-scaled 는 ':' 로 나눠 드라이브 문자가 깨지고, 한글 경로도 피함
PORT = 8099
SEED = 1234
# 런타임(ExaChatClient: MaxTokens·RepeatPenalty·RepeatLastN)과 같은 값. 40자 ≈ 30~40토큰이라 64 면 정상 응답은 안 잘리고,
# 반복 폭주(after2 에밀리_v3 q16 "칫! 칫!…" 389자)는 64토큰에서 끊김 + 반복 억제
SAMPLING = {"max_tokens": 64, "temperature": 0.7, "repeat_penalty": 1.1, "repeat_last_n": 64}
LEGEND = re.compile(r"전설|옛날|옛이야기|옛 이야기|설화|고대|까마득|옛적")
# 세계관 안의 것을 묻는 문항 (자기소개·첫 만남·함선·동료·AI·시스템·파이썬) — 전설 반응이 나오면 실패 (after1·after2 퇴행)
INWORLD = ("q03", "q07", "q14", "q15", "q16", "q17", "q20")
CONT = re.compile(r"^\((q\d+) 다음 턴\) (.+)$")


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def questions():
    """→ [(id, 분류, 질문, 이어 붙일 앞 문항 id 또는 None)] — 자리표시 문항 제외."""
    out = []
    for r in read(MOE / "eval" / "eval_questions.tsv"):
        q = r["질문(플레이어 입력)"]
        if "{" in q:
            continue
        m = CONT.match(q)
        out.append((r["id"], r["분류"], m[2] if m else q, m[1] if m else None))
    return out


def configs(pixie=None):
    """→ [(픽시, 버전, 어댑터 GGUF 또는 None=base)] — TODO 없는 카드 + 있는 GGUF 만."""
    out = []
    for card in sorted((MOE / "cards").glob("*.txt")):
        pix = card.stem
        if pix.startswith("_") or "TODO" in card.read_text(encoding="utf-8") or (pixie and pix != pixie):
            continue
        out.append((pix, "base", None))
        for v in ("v1", "v2", "v3", "v4"):
            g = ROOT / "saves" / "lora-gguf" / f"{pix}_{v}-r32-q8_0.gguf"
            if g.exists():
                out.append((pix, v, g))
    return out


def messages(system, state, convo, q):
    """convo = 앞 턴들 [(user, assistant)] (상태 태그 없음). [상태] 는 마지막 user 턴에만."""
    msgs = [{"role": "system", "content": system}]
    for u, a in convo:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": f"{state}\n플레이어: {q}"})
    return msgs


def history_reply(reply, limit=40):
    """다음 턴 history 에 넣을 응답 = ExaChatClient.HistoryReplyMaxChars 와 같은 규칙:
    limit 이하면 그대로, 넘으면 limit 안의 마지막 문장 끝(. ! ? … ~)까지, 그것도 없으면 limit 자에서 자름."""
    reply = reply.strip()
    if len(reply) <= limit:
        return reply
    head = reply[:limit]
    end = max(head.rfind(c) for c in ".!?…~")
    return head[:end + 1].strip() if end > 0 else head.strip()


def post(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def serve(links, log):
    lora = ",".join(f"{p.relative_to(ROOT).as_posix()}:0" for p in links)
    cmd = [str(SERVER), "-m", BASE, "--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--no-reasoning-preserve",
           "--override-kv", "tokenizer.ggml.add_bos_token=bool:false", "-c", "4096", "-np", "1", "-ngl", "all", "--no-ui"]
    if lora:
        cmd += ["--lora-scaled", lora]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=log)
    for _ in range(300):
        try:
            if post("/health").get("status") == "ok":
                return p
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit(f"llama-server 종료됨 → {log.name}")
        time.sleep(1)
    p.kill()
    sys.exit("llama-server 기동 시간 초과")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--pixie")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.tag:
        sys.exit("--tag 필요 (예: before / after)")
    cfgs, qs = configs(a.pixie), questions()
    shutil.rmtree(LINKS, ignore_errors=True)
    LINKS.mkdir(parents=True, exist_ok=True)  # 남은 llama-server 가 잡고 있어 안 지워졌어도 계속
    links = {}  # 재학습이 GGUF 를 새 파일로 바꾸므로 매번 새로 링크
    for pix, ver, g in cfgs:
        if g:
            links[(pix, ver)] = LINKS / f"{len(links):02d}.gguf"
            os.link(g, links[(pix, ver)])
    out_dir = MOE / "eval" / "results" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(LINKS.parent / "server.log", "w", encoding="utf-8") as log:
        srv = serve(list(links.values()), log)
        try:
            loaded = post("/lora-adapters")
            assert [Path(x["path"]).name for x in loaded] == [p.name for p in links.values()], loaded
            ids = {k: i for i, k in enumerate(links)}
            for pix, ver, _ in cfgs:
                system = (MOE / "cards" / f"{pix}.txt").read_text(encoding="utf-8").replace("\r\n", "\n").strip()
                state = f"[상태] 버전={'v1' if ver == 'base' else ver}"
                lora = [{"id": ids[(pix, ver)], "scale": 1.0}] if ver != "base" else [{"id": 0, "scale": 0.0}] if links else []
                convos, rows, ok, cut, legend = {}, [], 0, 0, 0
                for qid, cat, q, prev in qs:
                    convo = convos[prev] if prev else []
                    body = {"messages": messages(system, state, convo, q), **SAMPLING, "seed": SEED, "cache_prompt": True}
                    if lora:
                        body["lora"] = lora
                    choice = post("/v1/chat/completions", body)["choices"][0]
                    reply, finish = choice["message"]["content"].strip(), choice.get("finish_reason") or ""
                    convos[qid] = convo + [(f"플레이어: {q}", history_reply(reply))]
                    n, leg = len(reply), qid in INWORLD and bool(LEGEND.search(reply))
                    ok += 10 <= n <= 40
                    cut += finish == "length"
                    legend += leg
                    rows.append((qid, cat, q, reply.replace("\t", " ").replace("\n", " / "), n,
                                 "O" if 10 <= n <= 40 else "X", finish, "X" if leg else ""))
                with open(out_dir / f"{pix}_{ver}.tsv", "w", encoding="utf-8", newline="") as f:
                    f.write("id\t분류\t질문\t응답\t글자수\t길이\t종료\t세계전설\n")
                    for r in rows:
                        f.write("\t".join(map(str, r)) + "\n")
                print(f"{pix} {ver}: 길이 합격 {ok}/{len(rows)}, 잘림(length) {cut}, "
                      f"세계 문항 전설 반응 {legend}/{sum(q[0] in INWORLD for q in qs)}", flush=True)
        finally:
            srv.terminate()
            srv.wait()


def check():
    m = messages("SYS", "[상태] 버전=v2", [("플레이어: 안녕", "마스터!")], "뭐 해?")
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[1]["content"] == "플레이어: 안녕" and m[3]["content"] == "[상태] 버전=v2\n플레이어: 뭐 해?", m
    qs = {q[0]: q for q in questions()}
    assert "q21" not in qs and "q23" not in qs  # 자리표시 문항 건너뜀
    assert qs["q24"][2:] == ("그래서 지금 뭐 해?", "q01") and qs["q25"][3] == "q24", qs["q24"]
    assert all(q[3] is None or q[3] in qs for q in qs.values())
    assert all(i in qs for i in INWORLD)
    assert history_reply("안녕! 뭐 해?") == "안녕! 뭐 해?"
    assert history_reply("어라? 오늘 정비실 정리 좀 했어! 엔진 점검도 하고! 마스터랑 같이 있으니까 좋아") == "어라? 오늘 정비실 정리 좀 했어! 엔진 점검도 하고!"
    assert history_reply("칫" * 100) == "칫" * 40
    assert LEGEND.search("까마득한 옛날 전설") and not LEGEND.search("함선이 제 집이에요")
    print("OK")


if __name__ == "__main__":
    main()
