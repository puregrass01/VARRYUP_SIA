"""소설 텍스트 → 캐릭터 페르소나 + 대사 장면 → 롤플레이 학습 데이터.

  pip install anthropic pydantic
  python extract_personas.py novel.txt --chars 하루,민준   # 인물 지정 (생략하면 대사 많은 주요 인물 자동 선정)
  python extract_personas.py novel.txt --backend claude-code  # API 키 없이 Claude 구독(Claude Code 로그인)으로 실행
  python extract_personas.py --check                       # API 없이 변환 로직 점검

단계 (결과는 work/<파일명>/ 에 저장, 이미 있으면 건너뜀 → 중단돼도 다시 실행하면 이어서 진행):
  1. personas.json   작품을 읽고 인물 프로필 추출. 직접 고쳐도 됨 (data/ 를 지우고 다시 실행하면 반영)
  2. scenes/*.json   청크마다 대사 장면 추출. 대사는 정규식으로 번호를 붙여 두고 LLM은 화자만 판별 → 원문 그대로 보존
  3. data/<이름>.jsonl        장면 단위 {"messages":[system,user,assistant,...]}  → train.py 용
     data/<이름>.turns.jsonl  assistant 턴마다 잘라 둔 것                         → LlamaFactory 용 (mask_history: true)
     data/dataset_info.json   LlamaFactory 데이터셋 등록 파일
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from paths import BASE_MODEL, ROOT  # noqa: F401  모든 캐시·임시 파일을 프로젝트 안으로 (다른 라이브러리보다 먼저)

from pydantic import BaseModel, Field

MODEL = "claude-opus-5-5"
PART_CHARS = 400_000   # 프로필 단계 1회 입력량(1M 토큰 컨텍스트 안쪽). 더 길면 앞에서부터 나눠 프로필을 누적 갱신
CHUNK_CHARS = 8_000    # 장면 단계 청크 크기
QUOTE = re.compile(r'“[^”]*”|"[^"\n]*"|「[^」]*」|『[^』]*』')  # 대사 후보. 작은따옴표(‘ ’)는 속생각이라 제외


# ---------- 스키마 ----------
class Relation(BaseModel):
    name: str
    relation: str = Field(description="관계. 예: 소꿉친구, 직속 상관")
    attitude: str = Field(description="그 인물을 부르는 호칭, 말투 등급(해체/해요체/하십시오체/해라체/하오체/하게체), 태도")


class Persona(BaseModel):
    name: str = Field(description="정식 이름")
    aliases: list[str] = Field(description="본문에서 이 인물을 가리키는 다른 이름·호칭·별명·친족어(형, 아가씨 등)")
    summary: str = Field(description="한 줄 소개")
    age_gender: str
    appearance: str
    personality: list[str]
    background: str
    motivation: str = Field(description="원하는 것, 두려워하는 것")
    likes: list[str]
    dislikes: list[str]
    speech_style: str = Field(description="1인칭(나/저 등), 기본 말투 등급(해체/해요체/하십시오체 등), 자주 쓰는 어미, 말버릇, 쓰지 않는 표현, 감정에 따른 변화")
    catchphrases: list[str] = Field(description="본문 대사 원문 그대로 3~8개. 말투가 잘 드러나는 것")
    relationships: list[Relation]


class Personas(BaseModel):
    characters: list[Persona]


class RawTurn(BaseModel):  # LLM 출력
    speaker: str = Field(description="정식 이름. 이름 없는 단역은 본문 지칭('경비병'). 화자를 확신할 수 없으면 '?'")
    quote: int = Field(description="대사면 본문의 대사 번호 n([n]“…”). 행동이면 0")
    action: str = Field(description="quote=0 일 때만: 그 인물의 짧은 행동·표정 묘사(현재형). 대사면 빈 문자열")


class RawScene(BaseModel):
    situation: str = Field(description="장면 직전 상황, 장소, 분위기 1~2문장")
    turns: list[RawTurn]


class RawScenes(BaseModel):
    scenes: list[RawScene]


class Turn(BaseModel):  # 저장·변환용 (대사 원문 복원 후)
    speaker: str
    kind: Literal["speech", "action"]
    text: str


class Scene(BaseModel):
    situation: str
    turns: list[Turn]


# ---------- 추출 (Claude API) ----------
def ask(client, system, user, schema):
    """구조화 출력 1회 호출. 실패·거절·잘림이면 None. client 가 None 이면 Claude Code CLI(구독)로 호출."""
    if client is None:
        return ask_cli(system, user, schema)
    r = client.beta.messages.parse(
        model=MODEL,
        max_tokens=20_000,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        output_format=schema,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # 정책 거절 시 서버가 대체 모델로 재시도
    )
    if r.stop_reason != "end_turn":
        print(f"  ! stop_reason={r.stop_reason} {getattr(r, 'stop_details', None) or ''}", file=sys.stderr)
        return None
    return r.parsed_output


def ask_cli(system, user, schema):
    """`claude -p` 헤드리스 호출. 도구·플러그인·MCP·사용자 설정을 끄고 JSON 스키마 검증 출력만 받는다.
    한국어 Windows 에서 깨지지 않게 입출력은 UTF-8 바이트로 주고받는다."""
    cmd = [shutil.which("claude") or "claude", "-p", "--model", "opus", "--tools", "",
           "--setting-sources", "project", "--strict-mcp-config", "--disable-slash-commands",
           "--no-session-persistence", "--output-format", "json", "--system-prompt", system,
           "--json-schema", json.dumps(schema.model_json_schema())]
    try:
        r = subprocess.run(cmd, input=user.encode("utf-8"), capture_output=True, timeout=1800,
                           cwd=tempfile.gettempdir())  # 프로젝트 CLAUDE.md·설정이 끼어들지 않게
        d = json.loads(r.stdout.decode("utf-8"))
        if d.get("is_error") or d.get("structured_output") is None:
            raise RuntimeError(d.get("result") or d.get("subtype"))
        return schema.model_validate(d["structured_output"])
    except Exception as e:  # 실패는 None → 해당 청크는 다음 실행 때 재시도
        print(f"  ! claude-code 실패: {str(e)[:300]}", file=sys.stderr)
        return None


PROFILE_SYS = """너는 소설 속 인물을 롤플레이 챗봇으로 옮기기 위한 인물 분석가다.
규칙:
- 본문에 근거한 내용만 쓴다. 근거가 없으면 빈 문자열/빈 목록. 작품 밖 지식으로 채우지 않는다.
- speech_style 이 가장 중요하다: 1인칭, 말투 등급, 어미, 말버릇, 상대·감정에 따른 변화를 구체적으로.
- 말투 등급은 '반말/존댓말'이 아니라 해체·해요체·하십시오체·해라체·하오체·하게체로 적고, 상대별 차이는 relationships 에 적는다.
- catchphrases 는 본문 대사를 글자 그대로 옮긴다.
- aliases 에는 이 인물만 가리키는 이름·호칭·별명만 넣는다. 대명사(너, 그, 그녀)와 부를 때 붙는 조사형(OO야)은 넣지 않는다.
- 기존 프로필이 주어지면 새 본문으로 보강·수정한 전체 목록을 다시 낸다(인물 누락 금지)."""


def extract_personas(client, text, chars, top):
    target = f"대상 인물: {', '.join(chars)}" if chars else f"대사가 많은 주요 인물 상위 {top}명"
    personas = None
    parts = [text[i:i + PART_CHARS] for i in range(0, len(text), PART_CHARS)]
    for i, part in enumerate(parts):
        print(f"[profile] {i + 1}/{len(parts)}")
        prev = f"<기존 프로필>\n{personas.model_dump_json()}\n</기존 프로필>\n\n" if personas else ""
        personas = ask(client, PROFILE_SYS, f"{target}\n\n{prev}<본문>\n{part}\n</본문>", Personas) or personas
    if personas is None:
        sys.exit("프로필 추출 실패")
    return personas


SCENE_SYS = """너는 소설 본문에서 대사 장면을 나누고 화자를 판별하는 편집자다.
본문의 대사에는 [n]“…” 처럼 번호가 붙어 있다. 대사를 다시 쓰지 말고 번호(quote)로만 참조한다.
규칙:
- 본문 순서대로, 대사가 오가는 장면만 낸다. 대사 없는 서술 장면은 버린다.
- 번호 붙은 대사는 빠짐없이 순서대로 넣는다. 단, 대사가 아닌 것(책 제목, 강조, 간판 글귀 등)은 뺀다.
- speaker 는 아래 인물 목록의 정식 이름으로 통일한다(별명·호칭·대명사·친족어도 정식 이름으로).
- '라고 말했다', '하고 ~했다' 같은 꼬리말이 없는 대사는 대화 차례와 문맥으로 판별하고, 확신할 수 없으면 '?' 로 둔다. 추측하지 않는다.
- 서술 중 인물의 의미 있는 행동·표정만 quote=0 인 action 으로 짧게 넣는다.

<인물 목록>
{roster}
</인물 목록>"""


def chunk(text, size):
    out, buf = [], ""
    for line in text.splitlines(keepends=True):
        if len(buf) + len(line) > size and buf:
            out.append(buf)
            buf = ""
        buf += line
    return out + [buf] if buf.strip() else out
    # ponytail: 청크 경계에서 장면이 잘림. 손실이 크면 앞 청크 끝 몇 줄을 겹쳐 넣기


def mark_quotes(text):
    """대사마다 [n] 번호를 붙이고 {n: 대사 원문} 을 돌려준다."""
    quotes = {}

    def sub(m):
        quotes[len(quotes) + 1] = m.group(0)[1:-1].strip()
        return f"[{len(quotes)}]{m.group(0)}"

    return QUOTE.sub(sub, text), quotes


def resolve(raw: RawScenes, quotes) -> list[Scene]:
    """번호 → 원문 대사로 복원. 없는 번호·중복 번호·빈 대사는 버림."""
    used, out = set(), []
    for s in raw.scenes:
        turns = []
        for t in s.turns:
            if t.quote:
                if quotes.get(t.quote) and t.quote not in used:
                    used.add(t.quote)
                    turns.append(Turn(speaker=t.speaker, kind="speech", text=quotes[t.quote]))
            elif t.action.strip():
                turns.append(Turn(speaker=t.speaker, kind="action", text=t.action.strip()))
        if turns:
            out.append(Scene(situation=s.situation.strip(), turns=turns))
    return out


def extract_scenes(client, text, personas, out_dir, workers):
    roster = "\n".join(f"- {p.name} (별칭: {', '.join(p.aliases) or '없음'})" for p in personas.characters)
    system = SCENE_SYS.format(roster=roster)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = chunk(text, CHUNK_CHARS)

    def run(i):
        f = out_dir / f"{i:05d}.json"
        if f.exists():
            return
        marked, quotes = mark_quotes(chunks[i])
        scenes = []
        if quotes:  # 대사 없는 청크는 API 호출 생략
            raw = ask(client, system, f"<본문>\n{marked}\n</본문>", RawScenes)
            if raw is None:  # 실패한 청크는 파일을 안 만들어 다음 실행 때 재시도
                print(f"[scenes] {i + 1}/{len(chunks)} 실패")
                return
            scenes = resolve(raw, quotes)
        f.write_text(json.dumps({"scenes": [s.model_dump() for s in scenes]}, ensure_ascii=False), encoding="utf-8")
        print(f"[scenes] {i + 1}/{len(chunks)}")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, range(len(chunks))))


# ---------- 학습 데이터 변환 (API 불필요) ----------
def card(p: Persona) -> str:
    rel = "\n".join(f"  - {r.name}({r.relation}): {r.attitude}" for r in p.relationships)
    quotes = " / ".join(f'"{q}"' for q in p.catchphrases)
    return "\n".join(line for line in [
        f"너는 「{p.name}」이다. {p.summary}",
        f"- 나이/성별: {p.age_gender}" if p.age_gender else "",
        f"- 외모: {p.appearance}" if p.appearance else "",
        f"- 성격: {', '.join(p.personality)}" if p.personality else "",
        f"- 배경: {p.background}" if p.background else "",
        f"- 동기: {p.motivation}" if p.motivation else "",
        f"- 좋아함: {', '.join(p.likes)}" if p.likes else "",
        f"- 싫어함: {', '.join(p.dislikes)}" if p.dislikes else "",
        f"- 말투: {p.speech_style}",
        f"- 자주 하는 말: {quotes}" if quotes else "",
        f"- 관계:\n{rel}" if rel else "",
        f"항상 {p.name}{ro(p.name)} 대사와 *행동*으로만 답한다.",
    ] if line)


def ro(name):
    """'로서/으로서': 받침이 있으면 '으로서'(ㄹ 받침은 '로서')."""
    c = ord(name[-1]) - 0xAC00 if name else -1
    return "로서" if not 0 <= c < 11172 or c % 28 in (0, 8) else "으로서"


def to_sample(scene: Scene, p: Persona):
    """장면 1개 → messages. 대상 인물 = assistant, 나머지 = user."""
    if any(t.speaker == "?" for t in scene.turns):
        return None  # 화자 불명 장면은 통째로 버림 (오답 학습 방지)
    if not any(t.speaker == p.name and t.kind == "speech" for t in scene.turns):
        return None
    others = list(dict.fromkeys(t.speaker for t in scene.turns if t.speaker != p.name))
    msgs = []
    for t in scene.turns:
        role = "assistant" if t.speaker == p.name else "user"
        text = f"*{t.text.strip()}*" if t.kind == "action" else t.text.strip()
        if role == "user" and len(others) > 1:
            text = f"{t.speaker}: {text}"
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n" + text
        else:
            msgs.append({"role": role, "content": text})
    if msgs[0]["role"] == "assistant":
        msgs.insert(0, {"role": "user", "content": f"({scene.situation})"})
    if msgs[-1]["role"] == "user":
        msgs.pop()  # LlamaFactory 는 assistant 로 끝나지 않는 샘플을 버림
    if len(msgs) < 2:
        return None
    who = f"[사용자 역할] {others[0]}" if len(others) == 1 else f"[등장인물] {', '.join(others)}"
    system = f"{card(p)}\n\n[상황] {scene.situation}\n{who}"
    # Kanana 템플릿은 모든 메시지를 trim 하므로 학습 데이터도 맞춰 둠
    return {"messages": [{"role": "system", "content": system.strip()},
                         *({"role": m["role"], "content": m["content"].strip()} for m in msgs)]}


def split_turns(sample):
    """assistant 턴마다 그 턴까지 자른 샘플들. LlamaFactory(mask_history: true)에서
    Kanana 공식 템플릿(빈 <think> 블록은 마지막 턴에만)과 똑같이 렌더링되면서 모든 턴이 학습됨."""
    m = sample["messages"]
    meta = {k: v for k, v in sample.items() if k != "messages"}  # stage·layer 등 (LlamaFactory 는 다른 열을 버림)
    return [{**meta, "messages": m[:i + 1]} for i, x in enumerate(m) if x["role"] == "assistant"]


LF_TAGS = {"role_tag": "role", "content_tag": "content", "user_tag": "user",
           "assistant_tag": "assistant", "system_tag": "system"}


def write_dataset(data_dir: Path, name: str, rows):
    """<name>.jsonl(train.py) + <name>.turns.jsonl(LlamaFactory) 저장, dataset_info.json 에 등록(기존 항목 유지)."""
    data_dir.mkdir(parents=True, exist_ok=True)

    def dump(path, items):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")

    dump(data_dir / f"{name}.jsonl", rows)
    dump(data_dir / f"{name}.turns.jsonl", [t for r in rows for t in split_turns(r)])
    info_f = data_dir / "dataset_info.json"
    info = json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else {}
    info[name] = {"file_name": f"{name}.turns.jsonl", "formatting": "sharegpt",
                  "columns": {"messages": "messages"}, "tags": LF_TAGS}
    # ASCII 이스케이프로 저장: LlamaFactory 가 인코딩 지정 없이 열어서 한국어 Windows(cp949)에서 한글이 깨짐
    info_f.write_text(json.dumps(info, ensure_ascii=True, indent=2), encoding="utf-8")


def build(personas, scenes_dir, data_dir):
    scenes = [Scene(**s) for f in sorted(scenes_dir.glob("*.json"))
              for s in json.loads(f.read_text(encoding="utf-8"))["scenes"]]
    for p in personas.characters:
        rows = [s for s in (to_sample(sc, p) for sc in scenes) if s]
        if not rows:
            print(f"[build] {p.name}: 샘플 없음")
            continue
        write_dataset(data_dir, p.name, rows)
        print(f"[build] {p.name}: 장면 {len(rows)}개 → {data_dir / (p.name + '.jsonl')}")


# ---------- 점검 ----------
def check():
    marked, q = mark_quotes('하루가 말했다. “왜 이제 와.”\n‘바보.’\n"미안." 민준이 웃었다. 『어린 왕자』를 펼쳤다.')
    assert q == {1: "왜 이제 와.", 2: "미안.", 3: "어린 왕자"}, q          # 속생각(‘ ’) 제외
    assert marked.startswith("하루가 말했다. [1]“왜 이제 와.”"), marked

    raw = RawScenes(scenes=[RawScene(situation=" 비 오는 밤. ", turns=[
        RawTurn(speaker="하루", quote=0, action="창밖을 본다"),
        RawTurn(speaker="하루", quote=1, action=""),
        RawTurn(speaker="민준", quote=2, action=""),
        RawTurn(speaker="민준", quote=2, action=""),     # 중복 번호 → 버림
        RawTurn(speaker="민준", quote=9, action=""),     # 없는 번호 → 버림
    ])])
    sc = resolve(raw, q)[0]
    assert [(t.speaker, t.kind, t.text) for t in sc.turns] == [
        ("하루", "action", "창밖을 본다"), ("하루", "speech", "왜 이제 와."), ("민준", "speech", "미안.")]

    p = Persona(name="하루", aliases=[], summary="츤데레 고양이 수인.", age_gender="", appearance="",
                personality=["츤데레"], background="", motivation="", likes=[], dislikes=[],
                speech_style="해체, 끝을 흐림", catchphrases=["흥."], relationships=[])
    sc.turns += [Turn(speaker="하루", kind="speech", text=" ...흥. "), Turn(speaker="민준", kind="speech", text="화났어?")]
    m = to_sample(sc, p)["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant"], m
    assert m[1]["content"] == "(비 오는 밤.)"                     # 대상이 먼저 말하면 상황을 user 로
    assert m[2]["content"] == "*창밖을 본다*\n왜 이제 와."         # 같은 화자 연속 턴 병합
    assert m[4]["content"] == "...흥."                              # trim, 끝의 user 턴 제거
    assert "[사용자 역할] 민준" in m[0]["content"]

    turns = split_turns({"messages": m})
    assert [len(t["messages"]) for t in turns] == [3, 5] and all(t["messages"][-1]["role"] == "assistant" for t in turns)

    unknown = Scene(situation="", turns=[Turn(speaker="?", kind="speech", text="누구?"), *sc.turns])
    assert to_sample(unknown, p) is None                            # 화자 불명 장면 버림
    multi = Scene(situation="", turns=[Turn(speaker="민준", kind="speech", text="야"),
                                       Turn(speaker="소라", kind="speech", text="안녕"),
                                       Turn(speaker="하루", kind="speech", text="시끄러.")])
    assert to_sample(multi, p)["messages"][1]["content"] == "민준: 야\n소라: 안녕"   # 다자 장면은 이름 표기

    d = Path(tempfile.mkdtemp())
    write_dataset(d, "하루", [{"messages": m}])
    write_dataset(d, "exa", [{"messages": m}])
    raw_info = (d / "dataset_info.json").read_bytes()
    assert raw_info.isascii() and set(json.loads(raw_info)) == {"하루", "exa"}  # cp949 에서도 읽힘, 기존 항목 유지
    assert len((d / "하루.turns.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    shutil.rmtree(d)  # 실패하면 남겨서 들여다볼 수 있게, 통과하면 지움
    print("OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="UTF-8 소설 텍스트 파일")
    ap.add_argument("--chars", default="", help="쉼표로 구분한 인물 이름")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--workers", type=int, help="동시 호출 수 (기본: api 8, claude-code 3)")
    ap.add_argument("--backend", choices=["api", "claude-code"], default="api",
                    help="api: ANTHROPIC_API_KEY / claude-code: Claude 구독(Claude Code 로그인)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.text:
        ap.error("텍스트 파일을 지정하세요")

    if a.backend == "api":
        import anthropic
        client = anthropic.Anthropic()
    else:
        client = None  # ask() 가 claude CLI 로 호출
    a.workers = a.workers or (8 if client else 3)
    text = Path(a.text).read_text(encoding="utf-8")
    work = Path(a.work) / Path(a.text).stem
    work.mkdir(parents=True, exist_ok=True)

    pf = work / "personas.json"
    if not pf.exists():
        chars = [c.strip() for c in a.chars.split(",") if c.strip()]
        pf.write_text(extract_personas(client, text, chars, a.top).model_dump_json(indent=2), encoding="utf-8")
        print(f"→ {pf} 저장")
    personas = Personas.model_validate_json(pf.read_text(encoding="utf-8"))

    extract_scenes(client, text, personas, work / "scenes", a.workers)
    build(personas, work / "scenes", work / "data")


if __name__ == "__main__":
    main()
