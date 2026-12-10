"""OCR 대본 TSV → 픽시 1기의 LlamaFactory 학습 데이터 (INPUT_FORMAT.md 형식).

  python moe/scripts/tsv_to_turns.py --check
  python moe/scripts/tsv_to_turns.py --pixie 레아스 --version v1 --out data
      → data/레아스_v1.turns.jsonl + data/dataset_info.json 항목(레아스_v1) 추가
  (저장소 루트에서 실행. 표준 라이브러리만 사용. 대본은 moe/dataset/ — build_dataset.py 결과)

데이터 고르기 = versions/version_boundaries.tsv 의 그 픽시·버전 행:
  episodes      이 버전까지 포함할 픽시 에피소드 번호 (누적, 예 "1,2")
  story_ch_max  포함할 메인 스토리 마지막 장(moe/dataset/story/chNN_MM.tsv). v4 전용, 픽시마다 다름.
                v1~v3 은 메인 스토리 없이 에피소드만. v4 인데 비어 있으면 중단(미정)

변환 규칙 (장면 = TSV 파일 1개 = 대화 1개):
  - 대상 픽시가 연달아 말한 줄 묶음 = assistant 턴 1개 (줄은 공백으로 이음)
  - 그 앞(직전 assistant 턴 이후)의 다른 줄 = user 턴. Player 줄은 "플레이어: …", 다른 화자는 "[장면] 화자: …",
    화자 없는 지문은 "[지문] …". 최근 --ctx 줄만 남김
  - 마지막 user 턴 맨 앞에만 "[상태] …" 줄 (런타임과 같게). 히스토리는 이전 --hist 쌍 + 이번 턴
  - assistant 턴이 --max-chars(기본 40) 를 넘으면 샘플 제외(개수 출력). 응답 길이 10~40자
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # moe/


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_state_vocab(path=None):
    p = Path(path) if path else HERE / "format" / "state_vocab.json"
    return json.loads(p.read_text(encoding="utf-8"))


def format_state(version, include_emote=False, vocab=None, stage_key=None, emotion=None, expression_key=None):
    if not include_emote:
        return f"[상태] 버전={version}"
    v = vocab if vocab is not None else load_state_vocab()
    s_key = stage_key or v.get("versionDefaultStage", {}).get(version) or v["stages"][0]["key"]
    stage = next((s for s in v["stages"] if s["key"] == s_key), v["stages"][0])
    emo = emotion if emotion in v["emotions"] else v["defaultEmotion"]
    e_key = expression_key or v["defaultExpression"]
    expr = next((e for e in v["expressions"] if e["key"] == e_key or e["label"] == e_key), v["expressions"][0])
    return f"[상태] 버전={version} | 관계={stage['label']} | 감정={emo} | 표정={expr['label']} | 어조={stage['speechTone']}"


def load_alias():
    p = HERE / "dataset" / "speaker_alias.tsv"
    return {r["ocr"]: r["정규"] for r in read_tsv(p)} if p.exists() else {}


def rows_of(path, alias):
    out = []
    for r in read_tsv(path):
        text = (r.get("본문") or "").strip()
        if text:
            spk = (r.get("화자") or "").strip()
            out.append((alias.get(spk, spk), text))
    return out


def user_text(ctx):
    lines = []
    for spk, text in ctx:
        if spk == "Player":
            lines.append(f"플레이어: {text}")
        elif spk:
            lines.append(f"[장면] {spk}: {text}")
        else:
            lines.append(f"[지문] {text}")
    return "\n".join(lines) or "(대화 시작)"


def convert(rows, pixie, system, state, ctx_n=6, hist=6, max_chars=40):
    """장면 1개 → 샘플 목록(각 샘플 = 마지막 assistant 턴만 학습). 반환 (samples, dropped)."""
    pairs, ctx, samples, dropped, i = [], [], [], 0, 0
    while i < len(rows):
        if rows[i][0] != pixie:
            ctx.append(rows[i]); i += 1; continue
        block = []
        while i < len(rows) and rows[i][0] == pixie:
            block.append(rows[i][1]); i += 1
        reply = " ".join(block)
        pairs.append((user_text(ctx[-ctx_n:]), reply)); ctx = []
        if len(reply) > max_chars:
            dropped += 1; continue
        h = pairs[-(hist + 1):]  # 이전 hist 쌍 + 이번 턴: ExaChatClient 가 이전 MaxHistoryPairs(6)쌍까지 보냄
        msgs = [{"role": "system", "content": system}]
        for k, (u, a) in enumerate(h):
            msgs.append({"role": "user", "content": f"{state}\n{u}" if k == len(h) - 1 else u})
            msgs.append({"role": "assistant", "content": a})
        samples.append({"messages": msgs})
    return samples, dropped


def ep_no(path):
    m = re.search(r"ep_(\d+)", path.stem)
    return int(m[1]) if m else None


def pick_files(pixie, episodes, story_ch_max):
    files = []
    for p in sorted((HERE / "dataset" / "story").glob("ch*.tsv")):
        if not p.name.endswith(".mission.tsv") and int(p.stem[2:4]) <= story_ch_max:
            files.append(p)
    ep_dir = HERE / "dataset" / "episodes" / pixie
    files += [p for p in sorted(ep_dir.glob("ep_*.tsv")) if ep_no(p) in episodes]
    return files


def build(pixie, version, ctx=6, hist=6, max_chars=40, include_emote=False):
    """픽시·버전 1개 → (samples, dropped, files). run_all.py 는 이 결과의 지문으로 다시 학습할지 정한다."""
    row = next((r for r in read_tsv(HERE / "versions" / "version_boundaries.tsv")
                if r["픽시"] == pixie and r["버전"] == version), None)
    if not row:
        sys.exit(f"version_boundaries.tsv 에 {pixie} {version} 행 없음")
    card = HERE / "cards" / f"{pixie}.txt"
    system = card.read_text(encoding="utf-8").strip()
    if "TODO" in system:
        sys.exit(f"{card} 에 TODO 가 남아 있음 → 카드부터 완성")
    episodes = {int(x) for x in row["episodes"].split(",") if x.strip()}
    state = format_state(version, include_emote=include_emote)
    alias = load_alias()
    if version == "v4" and not row["story_ch_max"].strip():
        sys.exit(f"{pixie} v4 의 story_ch_max(메인 챕터) 미정 → 사용자에게 받기")
    ch_max = int(row["story_ch_max"]) if version == "v4" else 0
    samples, dropped, files = [], 0, pick_files(pixie, episodes, ch_max)
    if not files:
        sys.exit(f"{pixie} 대본 없음 (moe/dataset/episodes/{pixie}/) → OCR 대기")
    for p in files:
        s, d = convert(rows_of(p, alias), pixie, system, state, ctx, hist, max_chars)
        samples += s; dropped += d
    return samples, dropped, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pixie")
    ap.add_argument("--version")
    ap.add_argument("--out", default="data")
    ap.add_argument("--ctx", type=int, default=6)
    ap.add_argument("--hist", type=int, default=6)
    ap.add_argument("--max-chars", type=int, default=40)
    ap.add_argument("--include-emote", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    samples, dropped, files = build(a.pixie, a.version, a.ctx, a.hist, a.max_chars, include_emote=a.include_emote)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = f"{a.pixie}_{a.version}"
    with open(out / f"{name}.turns.jsonl", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    info_p = out / "dataset_info.json"
    info = json.loads(info_p.read_text(encoding="utf-8")) if info_p.exists() else {}
    info[name] = {"file_name": f"{name}.turns.jsonl", "formatting": "sharegpt", "columns": {"messages": "messages"},
                  "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                           "assistant_tag": "assistant", "system_tag": "system"}}
    # ASCII 이스케이프: LlamaFactory 가 인코딩 지정 없이 열어서 한국어 Windows(cp949)에서 한글 키가 깨짐 (stage_data.py 와 같음)
    info_p.write_text(json.dumps(info, ensure_ascii=True, indent=2), encoding="utf-8")
    lens = sorted(len(s["messages"][-1]["content"]) for s in samples) or [0]
    print(f"{name}: files {len(files)}, samples {len(samples)}, dropped(>{a.max_chars}자) {dropped}, "
          f"reply len median {lens[len(lens) // 2]} p90 {lens[int(len(lens) * .9)]}")


def check():
    rows = [("", "지문"), ("Player", "안녕"), ("카나", "늦었어요"), ("레아스", "마스터!"), ("레아스", "반가워요"),
            ("Player", "응"), ("레아스", "x" * 99), ("Player", "또"), ("레아스", "네")]
    s, d = convert(rows, "레아스", "SYS", "[상태] 버전=v1", max_chars=40)
    assert d == 1 and len(s) == 2, (d, s)
    m = s[0]["messages"]
    assert m[1]["content"] == "[상태] 버전=v1\n[지문] 지문\n플레이어: 안녕\n[장면] 카나: 늦었어요", m[1]
    assert m[2]["content"] == "마스터! 반가워요"
    m = s[1]["messages"]  # 히스토리에 제외된 긴 턴도 남고, [상태]는 마지막 user 턴에만
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user", "assistant"]
    assert not m[1]["content"].startswith("[상태]") and m[5]["content"].startswith("[상태]")
    assert m[-1]["content"] == "네"
    rows = [r for k in range(8) for r in (("Player", f"q{k}"), ("레아스", f"a{k}"))]
    m = convert(rows, "레아스", "SYS", "[상태] 버전=v1")[0][-1]["messages"]
    assert len(m) == 1 + 2 * 7 and m[1]["content"] == "플레이어: q1", m  # 이전 6쌍 + 이번 턴 = 런타임 상한과 같게
    vocab = load_state_vocab()
    assert len(vocab["stages"]) == 6 and len(vocab["emotions"]) == 10 and len(vocab["expressions"]) == 8
    assert format_state("v1", False) == "[상태] 버전=v1"
    st_emote = format_state("v2", True, vocab=vocab)
    assert st_emote == "[상태] 버전=v2 | 관계=조금 친해짐 | 감정=평온 | 표정=무표정 | 어조=편안하고 장난기 섞어, 호감을 드러내기 시작", st_emote
    em = convert([("Player", "안녕"), ("레아스", "안녕?")], "레아스", "SYS", st_emote)[0][0]["messages"]
    assert em[1]["content"] == f"{st_emote}\n플레이어: 안녕", em
    print("OK")


if __name__ == "__main__":
    main()
