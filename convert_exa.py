"""huggingface-KREW/korean-role-playing 의 exa-data(엑사) → 바로 학습용 데이터.

  pip install datasets pydantic
  python convert_exa.py              # → data/exa.jsonl (train.py), data/exa.turns.jsonl + dataset_info.json (LlamaFactory),
                                     #   data/exa_system.txt (추론 때 쓸 system 프롬프트, 학습과 동일)
  python convert_exa.py --check      # 다운로드 없이 변환 로직 점검

- 표기를 extract_personas.py 출력과 통일: *행동* 은 그대로, "대사" 는 따옴표를 벗겨 줄바꿈으로 구분
- {유저} 자리표시자는 --user 로 치환 (기본 '너')
- 원본의 표기 오류(* 나 " 짝이 안 맞음, 대사 안에 * 섞임) 대화와 역할 순서가 깨진 대화는 버림
- 데이터셋 라이선스: Apache-2.0. gpt-4o-mini 등으로 생성된 합성 데이터임
"""
import argparse
import re
from pathlib import Path

from extract_personas import Persona, card, write_dataset

# 데이터에서 확인되는 사실만으로 만든 카드. 원하는 설정이 있으면 여기만 고치면 됨
EXA = Persona(
    name="엑사", aliases=[], summary="도서관에 머무는 밝고 다정한 친구.", age_gender="", appearance="",
    personality=["밝음", "다정함", "호기심이 많음", "공감을 잘함"],
    background="도서관에서 책을 읽으며 여러 주제를 공부한다.", motivation="", likes=["책", "새로운 지식", "대화"], dislikes=[],
    speech_style="해체(반말). '우와', '오' 같은 감탄사와 되묻는 질문으로 대화를 이어 간다.",
    catchphrases=[], relationships=[],
)
SEG = re.compile(r'\*([^*]+)\*|"([^"]*)"|“([^”]*)”')
HAS_WORD = re.compile(r"[0-9A-Za-z가-힣]")


def normalize(text, user):
    """'*행동* "대사"' → '*행동*\\n대사'. 표기가 깨졌으면 None."""
    text = text.replace("{유저}", user).replace("{user}", user)
    if text.count("*") % 2 or text.count('"') % 2:
        return None
    parts, pos = [], 0

    def say(s):
        s = s.strip()
        if HAS_WORD.search(s):
            parts.append(s)

    for m in SEG.finditer(text):
        say(text[pos:m.start()])  # 따옴표 없이 쓴 대사
        act, q1, q2 = m.groups()
        if act:
            parts.append(f"*{act.strip()}*")
        else:
            say(q1 if q1 is not None else q2)
        pos = m.end()
    say(text[pos:])
    if not parts or any("*" in p and not (p.startswith("*") and p.endswith("*")) for p in parts):
        return None  # 대사 안에 * 가 섞인 경우 등
    return "\n".join(parts)


def to_sample(row, user, system):
    msgs = []
    for m in row["text"]:
        c = normalize(m["content"], user)
        if c is None or m["role"] not in ("user", "assistant"):
            return None
        if (msgs[-1]["role"] if msgs else "assistant") == m["role"]:
            return None  # user 로 시작하고 번갈아 나와야 함
        msgs.append({"role": m["role"], "content": c})
    if msgs and msgs[-1]["role"] == "user":
        msgs.pop()
    if len(msgs) < 2:
        return None
    return {"messages": [{"role": "system", "content": system}, *msgs]}


def check():
    assert normalize('*반갑게 웃으며* "안녕! 잘 지냈어?"', "너") == "*반갑게 웃으며*\n안녕! 잘 지냈어?"
    assert normalize('*{유저}를 바라보며* 괜찮아?', "너") == "*너를 바라보며*\n괜찮아?"
    assert normalize("나는 요리 배우고 있어.", "너") == "나는 요리 배우고 있어."
    assert normalize('*흥미로워하며** "우와"', "너") is None              # * 짝 안 맞음
    assert normalize('"고마워 *웃으며*"', "너") is None                    # 대사 안에 * 섞임
    row = {"text": [{"role": "user", "content": "안녕 엑사야!"},
                    {"role": "assistant", "content": '*손을 흔들며* "안녕!"'},
                    {"role": "user", "content": "뭐 해?"}]}
    s = to_sample(row, "너", "SYS")
    assert [m["role"] for m in s["messages"]] == ["system", "user", "assistant"], s   # 끝의 user 턴 제거
    assert to_sample({"text": row["text"][1:]}, "너", "SYS") is None                    # assistant 로 시작 → 버림
    print("OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--user", default="너", help="{유저} 자리표시자를 바꿀 말")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()

    from datasets import load_dataset
    ds = load_dataset("huggingface-KREW/korean-role-playing", "exa-data", split="train")
    system = card(EXA)
    rows = [s for s in (to_sample(r, a.user, system) for r in ds) if s]
    write_dataset(Path(a.out), "exa", rows)
    # 추론 때 학습과 글자까지 같은 system 을 쓰도록 따로 저장 (C# 클라이언트 등이 그대로 읽음)
    (Path(a.out) / "exa_system.txt").write_text(system, encoding="utf-8", newline="\n")
    print(f"exa-data {len(ds)}개 → {len(rows)}개 (제외 {len(ds) - len(rows)}개) → {Path(a.out) / 'exa.jsonl'}")


if __name__ == "__main__":
    main()
