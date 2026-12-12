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
  - + 보호 장면 dataset/protect/<픽시>.tsv (README §0.2 예외): 히스토리 없는 1턴 샘플, 버전 열 이하 버전에만.
    현실 고유명사 미끼 → 옛날 전설로만 들어 본 이름이라 모른다며 돌리기 / 대조 → 세계관 일반 개념에 평소처럼 답하기 /
    세계 → 세계관 고유명사(함선·동료·자기 이름·플레이어)에 평소처럼 (대본 대사 그대로, 그 에피소드 버전부터).
    형식 오류·10~40자 밖·평가용 용어(protect/terms.tsv 용도=평가)·대조/세계의 전설 표현·미끼의 함선 이름·
    세계 행 10개 미만이면 조용히 버리지 않고 중단
"""
import argparse
import csv
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # moe/


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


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


def mentions(text, term):
    """term 이 낱말로 나옴 = 바로 앞이 한글 음절이 아님 ("실험이란"·"무서울" 의 이란·서울 은 아님)."""
    i = text.find(term)
    while i != -1:
        if i == 0 or not "가" <= text[i - 1] <= "힣":
            return True
        i = text.find(term, i + 1)
    return False


VERSIONS = ("v1", "v2", "v3", "v4")
LEGEND = ("전설", "옛날", "옛이야기", "옛 이야기", "설화", "고대", "까마득", "문헌", "옛적", "아득")
MIN_WORLD = 10  # 세계 행 최소 개수: 없으면 세계관 이름까지 전설 취급하게 됨 (eval after1·after2)


def protect_rows(path, held, version="v3", min_chars=10, max_chars=40):
    """보호 장면 TSV(열: 종류 질문 응답 작성 [버전]) → 이 버전에 넣을 [(질문, 응답)]. held = 평가용 용어(학습 금지).

    종류: 미끼 = 현실 고유명사 → 전설로만 들어 봤다며 돌림 / 대조 = 세계관 일반 개념에 평소처럼 /
          세계 = 세계관 고유명사(함선·동료·자기 이름·플레이어·AI냐는 질문)에 평소처럼 — 전설 표현 금지.
    버전: 이 행을 넣을 최소 버전 (대본 대사에서 가져온 세계 행은 그 에피소드의 버전). 비면 v1.
    """
    if not path.exists():
        sys.exit(f"{path} 없음 → 보호 샘플부터 (docs/superpowers/specs/2026-12-11-pixie-immersion-protection-design.md)")
    out, world = [], 0
    for i, r in enumerate(read_tsv(path), 2):
        q, a = (r.get("질문") or "").strip(), (r.get("응답") or "").strip()
        kind, ver = r.get("종류"), (r.get("버전") or "v1").strip()
        bad = ((kind not in ("미끼", "대조", "세계") and "종류는 미끼|대조|세계")
               or (r.get("작성") not in ("claude", "사용자") and "작성은 claude|사용자")
               or (ver not in VERSIONS and "버전은 v1~v4")
               or (not q and "질문 비어 있음")
               or (not min_chars <= len(a) <= max_chars and f"응답 {len(a)}자 ({min_chars}~{max_chars}자)")
               or (kind != "미끼" and next((f"{kind} 응답에 전설 표현 '{w}'" for w in LEGEND if w in a), None))
               or (kind == "미끼" and "아스가르드" in a and "미끼 응답에 함선 이름(전설 표현과 붙어 학습됨)")
               or next((f"평가용 용어 '{t}' 는 학습 금지" for t in held if mentions(f"{q} {a}", t)), None))
        if bad:
            sys.exit(f"{path}:{i}: {bad}")
        world += kind == "세계"
        if VERSIONS.index(ver) <= VERSIONS.index(version):
            out.append((q, a))
    if world < MIN_WORLD:
        sys.exit(f"{path}: 세계 행 {world}개 (최소 {MIN_WORLD}) → 세계관 이름(함선·동료·자기 이름·플레이어)에 평소처럼 답하는 행부터")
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


def build(pixie, version, ctx=6, hist=6, max_chars=40):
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
    state = f"[상태] 버전={version}"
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
    prot = HERE / "dataset" / "protect"
    held = [r["용어"] for r in read_tsv(prot / "terms.tsv") if r["용도"] == "평가"]
    for q, a in protect_rows(prot / f"{pixie}.tsv", held, version, max_chars=max_chars):
        samples.append({"messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": f"{state}\n플레이어: {q}"},
                                     {"role": "assistant", "content": a}]})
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
    a = ap.parse_args()
    if a.check:
        return check()
    samples, dropped, files = build(a.pixie, a.version, a.ctx, a.hist, a.max_chars)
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
    assert mentions("이란 알아?", "이란") and mentions("여기 (서울)?", "서울")
    assert not mentions("실험이란 건", "이란") and not mentions("무서울 수도", "서울")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.tsv"
        world = [("세계", f"우리 함선 좋아? {k}", "그럼요! 이 함선이 제 집인걸요.", "claude", "v1") for k in range(MIN_WORLD - 1)]
        def rows(*rs, header="종류\t질문\t응답\t작성\t버전"):
            p.write_text(header + "\n" + "".join("\t".join(r) + "\n" for r in rs), encoding="utf-8")
        good = (("미끼", "트럼프 알아?", "트럼프요? 옛날 전설로만 들어 봤어요.", "claude", "v1"),
                ("대조", "커피 좋아해?", "실험이란 게 커피 없인 안 되죠!", "사용자", ""),
                ("세계", "레아스랑 친해?", "레아스는 제 둘도 없는 친구예요!", "claude", "v2"))
        rows(*good, *world)
        v1 = protect_rows(p, ["이란"], "v1")
        assert len(v1) == 2 + len(world) and ("레아스랑 친해?", "레아스는 제 둘도 없는 친구예요!") not in v1, v1
        assert len(protect_rows(p, ["이란"], "v2")) == 3 + len(world)  # 버전 열: v2 행은 v2 부터
        rows(*[r[:4] for r in good], *[r[:4] for r in world], header="종류\t질문\t응답\t작성")  # 옛 4열 파일 = 전부 v1
        assert len(protect_rows(p, ["이란"], "v1")) == 3 + len(world)
        for bad in (("미끼", "a", "짧아요", "claude", "v1"), ("미끼", "a", "x" * 41, "claude", "v1"),
                    ("기타", "a", "열 글자가 넘는 대답", "claude", "v1"), ("미끼", "a", "열 글자가 넘는 대답", "gpt", "v1"),
                    ("미끼", "이란 가 봤어?", "열 글자가 넘는 대답", "claude", "v1"), ("대조", "a", "열 글자가 넘는 대답", "claude", "v9"),
                    ("세계", "함선 좋아?", "아스가르드는 전설 속 함선이에요.", "claude", "v1"),
                    ("미끼", "뉴욕이야?", "여긴 아스가르드 함, 뉴욕은 전설이죠.", "claude", "v1"),
                    None):  # None = 세계 행 MIN_WORLD 미만
            rows(*good, *world[:-1]) if bad is None else rows(bad, *good, *world)
            try:
                protect_rows(p, ["이란"]); raise AssertionError(bad)
            except SystemExit:
                pass
    print("OK")


if __name__ == "__main__":
    main()
