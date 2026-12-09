"""단계별(stage-scoped) 학습 데이터. docs/story-lora-strategy.md 의 P1.

  python stage_data.py propose novel.txt [--n 30]          # → work/<책>/stages.json 후보. 직접 고쳐서 승인
  python stage_data.py build novel.txt [--chars 하루,민준]  # 페르소나·장면·원장 → 용어·카드·데이터 → 누출 감사 (종료 코드 0 깨끗/1 누출/2 LLM 실패·재실행/3 카드 상한 초과)
  python stage_data.py --check                              # 네트워크 없이 스텁 LLM 으로 전체 점검

누출 규칙: k단계의 모든 산출물은 본문[: k단계 끝] 만으로 만든다. 청크는 단계 경계를 넘지 않는다.
LLM 산출물(페르소나·장면·원장)은 있으면 건너뜀 → 중단돼도 다시 실행하면 이어서. 나머지는 매번 다시 만든다.
단, stages.json·본문·--chars·청크 크기가 바뀐 단계는 stages.lock.json 으로 알아채고 그 단계 장면과 그 단계부터의 페르소나·원장을 다시 만든다.
페르소나·원장 사슬 중간 파일을 지우면 그 뒤 파일도 다시 만든다(fold). 직접 고친 파일은 그대로 쓴다.

work/<책>/
  stages.json                        [{id, start, title}]  id 는 1..N, start 는 문자 위치(0부터 오름차순)
  personas/sNN.json                  k단계 스냅숏 = fold(k-1 스냅숏, k단계 본문)
  stage_NN/scenes/sNN_iiiii.json     k단계 본문 청크 i 의 장면
  ledgers/sNN.json                   k단계까지 누적 원장 {stage, facts, relationships, terms(이번 단계 후보)}
  terms_allow.txt                    (선택) 용어에서 뺄 일반어, 한 줄에 하나
  terms/all.json                     {용어: first_stage}
  terms/sNN.json                     first_stage > k 인 용어 목록 (C# 가드용)
  stage_cards/<인물>/sNN.txt         system 프롬프트 그 자체 (LF, utf-8)
  aug/stage_NN/<인물>_<layer>.jsonl  (선택) 보강 단계 산출물(stage_aug.py) → 감사·컷오프 후 data 로 합침
  data/stage_NN/<인물>_<layer>.(jsonl|turns.jsonl) + dataset_info.json   Tier 2
  data/<인물>_t1.*, data/<인물>_t1_dev.* + dataset_info.json              Tier 1
  data/replay_t1.*, data/stage_NN/replay.*   일반 대화 재생(--replay, 기본 data/exa.jsonl). layer=replay, 미래 용어 없는 대화만
                                             Tier 1 은 stage 0(어떤 용어도 없음) --replay-n 턴, Tier 2 는 그 단계 boundary+relation 턴 × --replay-frac
  data/dataset_info.json             Tier 1 + 모든 단계 데이터셋(sNN_<인물>_<layer>, file_name stage_NN/…). 없는 파일 항목은 지움
  stages.lock.json                   단계별 범위·본문 해시·청크 크기·대상 인물. 바뀌면 그 단계 장면, 그 단계부터 페르소나·원장을 다시
  audit/hits.json, audit/spotcheck.jsonl, audit/term_review.json([용어, 본문 첫 등장 단계, 제안 단계] 가 다른 것)
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import unicodedata
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Literal

from paths import ROOT  # 다른 라이브러리보다 먼저 (캐시·임시 파일을 프로젝트 안으로)

from pydantic import BaseModel, Field

from extract_personas import (BASE_MODEL, CHUNK_CHARS, LF_TAGS, PART_CHARS, PROFILE_SYS, SCENE_SYS, Personas, RawScenes,
                              Scene, ask, chunk, mark_quotes, resolve, ro, split_turns, to_sample, write_dataset)

TOKENIZER = str(BASE_MODEL)
CORE_MAX, STAGE_MAX, CUTOFF = 250, 400, 2048   # 카드 코어/단계 블록 토큰 상한, 학습 cutoff_len
VOICE_CAP, DEV_FRAC, SPOT_FRAC, SEED = 60, 0.1, 0.05, 42
LAYERS = ("voice", "boundary", "relation")
# 장 제목 줄: 제N장/제N화/N화/N장/Chapter N (+ 짧은 제목), 또는 숫자만 있는 줄
HEAD = re.compile(r"^[ \t]*(?:(?:제[ \t]*\d+[ \t]*[장화부편막]|\d+[ \t]*[장화]|chapter[ \t]+\d+)(?:[ \t.:\-][^\n]{0,40})?"
                  r"|\d{1,4}\.?)[ \t]*$", re.I | re.M)
UNKNOWN_LINE = "[모르는 것] 이 시점 뒤의 일은 아직 모른다. 모르는 일을 물으면 모른다고 하거나 {name}답게 얼버무린다."


def read(f):
    return Path(f).read_text(encoding="utf-8")


def write(f, s):
    """임시 파일에 쓰고 바꿔치기 → 중간에 죽어도 반쯤 쓴 파일이 '있음'으로 건너뛰어지지 않음."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(s, encoding="utf-8", newline="\n")
    os.replace(tmp, f)


def norm(s):
    """NFC + 폭 없는 문자 제거. 소설 본문과 용어 후보에 똑같이 → 글자 그대로 찾기가 NFD·U+200B 에 속지 않음."""
    return re.sub("[​-‍﻿]", "", unicodedata.normalize("NFC", s))


def one(s):
    return " ".join(str(s).split())  # 줄바꿈·연속 공백 제거 → 카드 레이아웃 고정


def sk(k):
    return f"s{k:02d}"


# ---------- 단계 ----------
def propose_stages(text, n=30):
    """장 제목이 2개 이상이면 장 경계(많으면 고르게 n개), 없으면 줄 경계에서 n등분."""
    heads = [(m.start(), m.group(0).strip()) for m in HEAD.finditer(text)]
    if len(heads) >= 2:
        heads = [heads[i * len(heads) // n] for i in range(n)] if len(heads) > n else heads
    else:
        starts = {0}
        for i in range(1, n):  # 빈 줄(문단 경계)이 반 조각 안에 있으면 거기, 아니면 다음 줄 시작
            t = len(text) * i // n
            p = text.find("\n\n", t - 1)
            p = p + 2 if 0 <= p < t + len(text) // n // 2 else text.find("\n", t - 1) + 1
            if p > 0 and text[p:].strip():
                starts.add(p)
        heads = [(s, f"{i}단계") for i, s in enumerate(sorted(starts), 1)]
    heads[0] = (0, heads[0][1])  # 첫 장 앞의 서두는 1단계에 포함
    return [{"id": i, "start": s, "title": t} for i, (s, t) in enumerate(heads, 1)]


def load_stages(path, n_chars):
    if not Path(path).exists():
        sys.exit(f"{path} 없음: 먼저 `stage_data.py propose <소설>` 로 만들고 확인·수정")
    st = json.loads(read(path))
    for s in st if isinstance(st, list) else [st]:
        if not (isinstance(s, dict) and type(s.get("id")) is int and type(s.get("start")) is int
                and isinstance(s.get("title"), str)):
            raise ValueError(f"stages.json: 항목은 {{id: 정수, start: 정수, title: 문자열}}: {s}")
    starts = [s["start"] for s in st]
    if not st or [s["id"] for s in st] != list(range(1, len(st) + 1)):
        raise ValueError("stages.json: id 는 1부터 빠짐없이")
    if starts[0] != 0 or any(a >= b for a, b in zip(starts, starts[1:])) or starts[-1] >= n_chars:
        raise ValueError("stages.json: start 는 0부터 오름차순·중복 없음·본문 길이 미만")
    if not all(one(s["title"]) for s in st):
        raise ValueError("stages.json: title 이 비었음")
    return st


def bounds(stages, n_chars):
    starts = [s["start"] for s in stages]
    return list(zip(starts, starts[1:] + [n_chars]))


def stage_chunks(text, stages, size=CHUNK_CHARS):
    """[(k, i, 청크)]. 단계마다 따로 자르므로 청크가 경계를 넘지 않음."""
    return [(k, i, c) for k, (a, b) in enumerate(bounds(stages, len(text)), 1) for i, c in enumerate(chunk(text[a:b], size))]


# ---------- 원장 스키마 ----------
class Fact(BaseModel):  # LLM 출력
    text: str = Field(description="이번 단계에서 새로 일어나거나 드러난 사실 한 문장")
    known_by: list[str] = Field(description="이 단계 끝까지 이 사실을 직접 겪거나 보거나 전해 들은 인물(정식 이름)")
    visibility: Literal["public", "private", "secret"] = Field(description="public 널리 알려짐 / private 관련자만 앎 / secret 숨겨짐")


class LedgerFact(Fact):
    id: str
    stage: int


class Relationship(BaseModel):
    a: str
    b: str
    a_calls_b: str = Field(description="a가 b를 부르는 호칭(본문 그대로). 모르면 빈 문자열")
    b_calls_a: str = Field(description="b가 a를 부르는 호칭(본문 그대로). 모르면 빈 문자열")
    level_ab: str = Field(description="a가 b에게 쓰는 말 높이(해체/해요체/하십시오체/해라체/하오체/하게체)")
    level_ba: str = Field(description="b가 a에게 쓰는 말 높이")
    trust_ab: str = Field(description="a가 지금까지 아는 것만으로 본 b에 대한 신뢰: 낮음/보통/높음 중 하나. a가 모르는 b의 속셈·비밀은 반영하지 않는다")
    trust_ba: str = Field(description="b가 지금까지 아는 것만으로 본 a에 대한 신뢰: 낮음/보통/높음 중 하나")
    a_knows_b_name: bool = Field(description="a가 이 시점에 b의 이름을 아는가")
    b_knows_a_name: bool = Field(description="b가 이 시점에 a의 이름을 아는가")


class Learned(BaseModel):
    id: str = Field(description="<이전 원장> 사실의 id")
    who: list[str] = Field(description="이번 단계에서 그 사실을 새로 알게 된 인물(정식 이름)")


class LedgerOut(BaseModel):  # LLM 출력
    facts: list[Fact]
    learned: list[Learned] = Field(description="이전 원장의 사실 중 이번 단계에서 새로 알게 된 인물이 생긴 것")
    relationships: list[Relationship] = Field(description="이번 단계 끝 시점의 전체 관계 목록(이전 것 포함해 갱신)")
    terms: list[str] = Field(description="이번 단계 본문에 글자 그대로 나오는, 이 작품 안에서만 쓰이는 고유 용어: 작중 인물·지명·조직·물건·칭호·사건 이름")


class Ledger(BaseModel):
    stage: int
    facts: list[LedgerFact]
    relationships: list[Relationship]
    terms: list[str]


STAGE_PROFILE_SYS = PROFILE_SYS + """
- 대상 인물 중 지금까지의 본문에 아직 나오지 않은 인물은 넣지 않는다. 본문 뒤의 전개를 추측하지 않는다.
- summary·personality·speech_style·motivation 은 그 인물 자신이 이 시점까지 아는 것만으로 쓴다. 서술자만 아는 사실, 다른 인물의 숨은 속셈·비밀, 그 인물이 모르는 정체는 쓰지 않는다.
- summary 는 60자 이내 한 문장, speech_style 은 200자 이내로 핵심만(1인칭과 말투 등급을 맨 앞에)."""

LEDGER_SYS = """너는 소설을 단계별로 읽으며 인물별 지식 원장을 기록하는 편집자다.
규칙:
- <이번 단계 본문> 에 나온 내용만 기록한다. 본문 뒤의 전개를 추측하거나 작품 밖 지식으로 채우지 않는다.
- facts: 이번 단계에서 새로 일어나거나 드러난 중요한 사실만. <이전 원장> 에 있는 것은 다시 쓰지 않는다.
- known_by: 그 사실을 이 시점까지 직접 겪거나 보거나 전해 들은 인물만. 그 자리에 없던 인물은 넣지 않는다.
- learned: <이전 원장> 의 사실을 이번 단계에서 새로 알게 된 인물이 있으면 {{id, who}}. 이전 사실 자체는 고쳐 쓰지 않는다.
- relationships: 서로 만난 인물 쌍만, 이번 단계 끝 시점 기준 전체 목록. 호칭은 본문 그대로. 신뢰는 각자 아는 것만으로.
- terms: 이 작품 안에서만 쓰여서, 등장하기 전에는 인물이 알 수 없는 고유 용어 중 이번 단계 본문에 글자 그대로 나오는 것(작중 인물 이름, 지명, 조직, 물건, 칭호, 사건 이름).
  현실의 일반 지식은 넣지 않는다: 일반 명사, 음식, 상표·서비스, 실존하는 작품·인물·장소(예: 김치찌개, 유튜브, 『어린 왕자』, 서울). 이런 것은 단계와 관계없이 인물이 이미 안다.
- 인물 이름은 <인물 목록> 의 정식 이름으로 쓴다.

<인물 목록>
{roster}
</인물 목록>"""


def roster(personas):
    return "\n".join(f"- {p.name} (별칭: {', '.join(p.aliases) or '없음'})" for p in personas.characters)


# ---------- 추출 (LLM). llm(system, user, schema) → 모델 또는 None ----------
def fold_personas(llm, text, prev, target):
    for i in range(0, len(text), PART_CHARS):
        pv = f"<기존 프로필>\n{prev.model_dump_json()}\n</기존 프로필>\n\n" if prev else ""
        prev = llm(STAGE_PROFILE_SYS, f"{target}\n\n{pv}<본문>\n{text[i:i + PART_CHARS]}\n</본문>", Personas)
        if prev is None:
            return None
    return prev


def fold_ledger(llm, text, prev, k, names):
    """원장 k = fold(원장 k-1, k단계 본문). learned 로 이전 사실의 known_by 를 넓힘(사본에만) → 원장 k 는 k 시점의 앎."""
    facts, rels, terms = [f.model_copy(deep=True) for f in prev.facts] if prev else [], prev.relationships if prev else [], []
    for i in range(0, len(text), PART_CHARS):
        prior = json.dumps({"facts": [f.model_dump() for f in facts], "relationships": [r.model_dump() for r in rels]},
                           ensure_ascii=False)
        out = llm(LEDGER_SYS.format(roster=names), f"<이전 원장>\n{prior}\n</이전 원장>\n\n"
                  f"<이번 단계 본문>\n{text[i:i + PART_CHARS]}\n</이번 단계 본문>", LedgerOut)
        if out is None:
            return None
        byid = {f.id: f for f in facts}
        for x in out.learned:
            if x.id in byid:
                byid[x.id].known_by = list(dict.fromkeys(byid[x.id].known_by + x.who))
        n0 = sum(f.stage == k for f in facts)
        facts += [LedgerFact(id=f"{sk(k)}f{n0 + j + 1:03d}", stage=k, **f.model_dump()) for j, f in enumerate(out.facts)]
        rels, terms = out.relationships, terms + out.terms
    return Ledger(stage=k, facts=facts, relationships=rels, terms=list(dict.fromkeys(terms)))


def scene_job(llm, system, f, piece):
    if f.exists():
        return True
    marked, quotes = mark_quotes(piece)
    scenes = []
    if quotes:  # 대사 없는 청크는 호출 생략
        raw = llm(system, f"<본문>\n{marked}\n</본문>", RawScenes)
        if raw is None:  # 파일을 안 만들어 다음 실행 때 재시도
            print(f"[scenes] {f.name} 실패")
            return False
        scenes = resolve(raw, quotes)
    write(f, json.dumps({"scenes": [s.model_dump() for s in scenes]}, ensure_ascii=False))
    print(f"[scenes] {f.name}")
    return True


def invalidate(text, stages, work, size, chars, top):
    """stages.lock.json(단계별 범위·본문 해시·청크 크기·대상 인물)과 비교. 바뀐 단계는 장면을 지우고,
    처음 바뀐 단계부터 끝까지 페르소나·원장(fold 사슬)을 지움. 잠금 파일이 없으면 지금 있는 파일을 그대로 인정."""
    f, n = work / "stages.lock.json", len(stages)
    keys = {str(k): {"start": a, "end": b, "sha1": hashlib.sha1(text[a:b].encode()).hexdigest(), "head": text[a:a + 40],
                     "size": size, "chars": list(chars), "top": top} for k, (a, b) in enumerate(bounds(stages, len(text)), 1)}
    old = json.loads(read(f)) if f.exists() else keys
    for k, key in keys.items():
        if k in old and old[k]["start"] == key["start"] and old[k]["head"] != key["head"]:
            sys.exit(f"본문이 바뀐 것 같음: {k}단계 start={key['start']} 의 첫 글자가 다름. "
                     f"stages.json 의 start 를 다시 맞추거나(propose --force) {f} 를 지우고 다시 실행")
    changed = sorted(int(k) for k in old.keys() | keys.keys() if old.get(k) != keys.get(k))
    for k in changed:
        shutil.rmtree(work / f"stage_{k:02d}", ignore_errors=True)
    for k in range(changed[0] if changed else n + 1, max(n, len(old)) + 1):
        for d in ("personas", "ledgers"):
            (work / d / f"{sk(k)}.json").unlink(missing_ok=True)
    if changed:
        print(f"[lock] 바뀐 단계 {changed} → 장면 다시, 페르소나·원장은 {sk(changed[0])}부터 다시")
    write(f, json.dumps(keys, ensure_ascii=False, indent=1))


def extract(llm, text, stages, work, chars, top, workers, size=CHUNK_CHARS):
    """페르소나 사슬(직렬) → 원장 사슬 ∥ 장면(병렬). 모두 끝났으면 True.
    사슬 중간 파일을 새로 만들면 그 뒤 파일은 낡은 fold 이므로 지우고 다시 만듦."""
    invalidate(text, stages, work, size, chars, top)
    bs, snaps, prev, dirty = bounds(stages, len(text)), [], None, False
    for k, (a, b) in enumerate(bs, 1):
        f = work / "personas" / f"{sk(k)}.json"
        if dirty:
            f.unlink(missing_ok=True)
        if not f.exists():
            dirty, upto, known = True, text[:b], {p.name: p for p in prev.characters} if prev else {}
            seen = [c for c in chars if c in upto or any(len(x) >= 2 and x in upto for x in getattr(known.get(c), "aliases", []))]
            # 지정 인물은 이미 등장한 사람만 알려 줌(뒤에 나올 이름을 미리 주지 않음)
            target = f"대상 인물: {', '.join(seen)}" if seen else None if chars else f"대사가 많은 주요 인물 상위 {top}명"
            p = fold_personas(llm, text[a:b], prev, target) if target else prev or Personas(characters=[])
            if p is None:
                print(f"[personas] {sk(k)} 실패")
                return False
            write(f, p.model_dump_json(indent=2))
            print(f"[personas] {sk(k)}")
        prev = Personas.model_validate_json(read(f))
        snaps.append(prev)

    def ledgers():
        prev, dirty = None, False
        for k, (a, b) in enumerate(bs, 1):
            f = work / "ledgers" / f"{sk(k)}.json"
            if dirty:
                f.unlink(missing_ok=True)
            if not f.exists():
                dirty = True
                led = fold_ledger(llm, text[a:b], prev, k, roster(snaps[k - 1]))
                if led is None:
                    print(f"[ledger] {sk(k)} 실패")
                    return False
                write(f, led.model_dump_json(indent=2))
                print(f"[ledger] {sk(k)}")
            prev = Ledger.model_validate_json(read(f))
        return True

    systems = [SCENE_SYS.format(roster=roster(s)) for s in snaps]
    jobs = [(systems[k - 1], work / f"stage_{k:02d}" / "scenes" / f"{sk(k)}_{i:05d}.json", c)
            for k, i, c in stage_chunks(text, stages, size)]
    with ThreadPoolExecutor(workers) as ex:
        led = ex.submit(ledgers)
        ok = all(list(ex.map(lambda j: scene_job(llm, *j), jobs)))
        return led.result() and ok


# ---------- 용어 ----------
def first_stages(text, stages, proposed, allow=()):
    """proposed {후보: 처음 제안된 단계} → ({용어: first_stage}, 검토 목록).
    글자 그대로 안 나오는 것, 2자 미만, allow 목록은 버림. first_stage = max(본문 첫 등장 단계, 제안 단계):
    짧은 이름이 앞 단계의 일반어 속에 들어 있어도('보라' ⊂ '보라.') 너무 이르게 잡혀 감사·가드에서 빠지지 않음.
    두 단계가 다르면 검토 목록에 [용어, 본문 첫 등장, 제안]. 늦게 제안된 진짜 용어는 감사가 시끄럽게 실패함
    → terms_allow.txt 에 넣거나 원장의 이른 단계 terms 에 추가."""
    starts, best, out, review = [s["start"] for s in stages], {}, {}, []
    for c, k in proposed.items():
        t = norm(one(c))
        best[t] = min(best.get(t, k), k)
    for t, k in sorted(best.items()):
        if t in allow or len(t) < 2 or (i := text.find(t)) < 0:
            continue
        v = bisect_right(starts, i)
        out[t] = max(v, k)
        if v != k:
            review.append([t, v, k])
    dropped = len(best) - len(out)
    print(f"[terms] 후보 {len(best)}개 → 용어 {len(out)}개 (본문에 글자 그대로 없음·2자 미만·allow {dropped}개 버림)")
    if not out or dropped > len(best) / 2:
        print("  ! 용어가 비었거나 절반 넘게 버려짐: 본문 인코딩·정규화와 원장 terms 를 확인 (감사가 헛돌 수 있음)")
    return out, review


def future(terms, k):
    return sorted(t for t, s in terms.items() if s > k)


# ---------- 카드 ----------
@lru_cache(None)
def tokenizer():
    from transformers import AutoTokenizer, logging
    logging.set_verbosity_error()
    return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)


def ntok(s):
    return len(tokenizer()(s, add_special_tokens=False)["input_ids"])


def nchat(msgs):
    return ntok(tokenizer().apply_chat_template(msgs, tokenize=False))


def _trim(render, lists, limit, what):
    """limit 토큰 안에 들 때까지 앞쪽 목록부터 끝 항목을 하나씩 버림(결정적). 버릴 게 없는데 넘치면 오류."""
    lists = [list(x) for x in lists]
    while ntok(s := render(*lists)) > limit:
        victim = next((x for x in lists if x), None)
        if victim is None:
            raise CardError(f"{what}: {ntok(s)} 토큰 > {limit}")
        victim.pop()
    return s


def speech_units(s):
    """말투 설명을 문장 단위로(한 문장뿐이면 쉼표 단위로). 코어가 넘칠 때 끝부터 버림."""
    u = [x for x in re.split(r"(?<=[.!?])\s+", one(s)) if x]
    return u if len(u) > 1 else [x for x in re.split(r"(?<=,)\s+", one(s)) if x]


def _core(p, quotes, traits, speech):
    return "\n".join(x for x in [
        one(f"너는 「{p.name}」이다. {p.summary}"),
        f"- 성격: {', '.join(map(one, traits))}" if traits else "",
        f"- 말투: {' '.join(speech).rstrip(',')}" if speech else "",
        "- 자주 하는 말: " + " / ".join(f'"{one(q)}"' for q in quotes) if quotes else "",
        f"항상 {p.name}{ro(p.name)} 대사와 *행동*으로만 답한다.",
    ] if x)


def _rel(name, r):
    """이 인물 쪽에서 본 관계 한 줄. 상대 이름을 모르면 이름 대신 부르는 말."""
    me_a = r.a == name
    other, calls, called, level, trust, knows = (
        (r.b, r.a_calls_b, r.b_calls_a, r.level_ab, r.trust_ab, r.a_knows_b_name) if me_a else
        (r.a, r.b_calls_a, r.a_calls_b, r.level_ba, r.trust_ba, r.b_knows_a_name))
    who = other if knows else one(calls) or "이름 모르는 상대"
    return f"- {who}: " + ", ".join(x for x in [
        f"내가 부르는 말 '{one(calls)}'" if one(calls) else "", f"나를 부르는 말 '{one(called)}'" if one(called) else "",
        f"말 높이 {one(level)}" if one(level) else "", f"신뢰 {one(trust)}" if one(trust) else ""] if x)


def _stage(p, title, facts_new_first, rels, goal):
    return "\n".join(x for x in [
        f"[현재 시점] {one(title)}",
        "[알고 있는 일]\n" + "\n".join(f"- {one(f.text)}" for f in reversed(facts_new_first)) if facts_new_first else "",
        "[만난 사람과 관계]\n" + "\n".join(_rel(p.name, r) for r in rels) if rels else "",
        f"[지금의 목표] {' '.join(goal).rstrip(',')}" if goal else "",
        UNKNOWN_LINE.format(name=p.name),
    ] if x)


def stage_card(p, k, title, ledger):
    """system 프롬프트 = 이 문자열 그 자체(학습·평가·C# 바이트 동일). 코어 ≤250, 단계 블록 ≤400 Kanana 토큰.
    넘치면 자주 하는 말 → 성격 → 말투 문장 끝부터, 목표 문장(첫 문장 제외) → 오래된 사실 → 관계 끝부터 버림.
    이 인물이 모르는 사실(known_by 밖)은 싣지 않음."""
    if ledger.stage != k:
        raise ValueError(f"원장 단계 {ledger.stage} != {k}")
    facts = [f for f in ledger.facts if p.name in f.known_by]
    if any(f.stage > k for f in facts):
        raise ValueError(f"{p.name} {sk(k)}: 미래 사실")
    rels = [r for r in ledger.relationships if p.name in (r.a, r.b) and r.a != r.b]
    core = _trim(lambda q, t, s: _core(p, q, t, s), [p.catchphrases, p.personality, speech_units(p.speech_style)],
                 CORE_MAX, f"{p.name} {sk(k)} 코어")
    # 목표는 단계마다 fold 로 길어지기만 함(35단계에서 765자 → 사실이 전부 밀려남). 첫 문장만 남기고 끝부터 먼저 버림
    goal = speech_units(p.motivation)
    stage = _trim(lambda g, f, r: _stage(p, title, f, r, goal[:1] + g), [goal[1:], facts[::-1], rels], STAGE_MAX,
                  f"{p.name} {sk(k)} 단계 블록")
    return f"{core}\n\n{stage}"


def appeared(p, upto):
    return p.name in upto or any(len(x) >= 2 and x in upto for x in p.aliases)


# ---------- 샘플 ----------
def tags(situation="", partners=(), state=None, unknown=()):
    """첫 user 턴 맨 위의 태그 줄. 고정 순서, 각각 선택. state 예: {"관계": "친구", "감정": "서운함"}"""
    return "\n".join(x for x in [
        f"(상황: {one(situation)})" if one(situation) else "",
        f"(상대: {', '.join(partners)})" if partners else "",
        "(상태: " + ", ".join(f"{a}={one(b)}" for a, b in state.items()) + ")" if state else "",
        f"(아직 모르는 것: {', '.join(unknown)})" if unknown else "",
    ] if x)


TAG_KEYS = ("상황", "상대", "상태", "아직 모르는 것")


def untag(s):
    """tags() 의 역: ({태그: 값}, 대사). 상대·아직 모르는 것은 목록, 상태는 dict. 순서가 틀리면 ValueError."""
    lines, out = s.split("\n"), {}
    while lines and (m := re.fullmatch(r"\((상황|상대|상태|아직 모르는 것): (.*)\)", lines[0])):
        if out and TAG_KEYS.index(m[1]) <= TAG_KEYS.index(list(out)[-1]):
            raise ValueError(f"태그 순서: {s[:80]}")
        v = m[2]
        out[m[1]] = v if m[1] == "상황" else dict(x.split("=", 1) for x in v.split(", ")) if m[1] == "상태" else v.split(", ")
        lines.pop(0)
    return out, "\n".join(lines)


def voice_sample(scene, p, card, k):
    """기존 to_sample 결과에서 system 을 단계 카드로, 장면 맥락을 첫 user 턴 태그로 옮김."""
    s = to_sample(scene, p)
    if not s:
        return None
    m = s["messages"][1:]
    first = "" if m[0]["content"] == f"({scene.situation})".strip() else m[0]["content"]  # 대상이 먼저 말한 장면
    others = list(dict.fromkeys(t.speaker for t in scene.turns if t.speaker != p.name))
    head = "\n".join(x for x in [tags(scene.situation, others), first] if x).strip()
    if not head:
        return None
    return {"stage": k, "layer": "voice",
            "messages": [{"role": "system", "content": card}, {"role": "user", "content": head}, *m[1:]]}


def fit(row):
    """CUTOFF 토큰 안에 드는 가장 긴 앞부분(assistant 로 끝남). 자르지 않고 턴 단위로 버림. 없으면 None."""
    return next((t for t in reversed(split_turns(row)) if nchat(t["messages"]) <= CUTOFF), None)


def n_turns(row):
    return sum(m["role"] == "assistant" for m in row["messages"])


def cap(rows, n, rng):
    """시드 고정으로 섞은 뒤 assistant 턴 합이 n 에 닿을 때까지."""
    rows, out, c = rows[:], [], 0
    rng.shuffle(rows)
    for r in rows:
        if c >= n:
            break
        out.append(r)
        c += n_turns(r)
    return out


def replay_rows(convs, n, k, rx):
    """일반 대화 재생: 미래 용어(first_stage > k)가 없는 대화를 시드로 섞어 assistant 턴 n개까지. 앞에서 N개 자르기 아님."""
    pool = [r for r in ({"stage": k, "layer": "replay", "messages": c["messages"]} for c in convs) if not leaks(r, rx)]
    return cap(pool, n, random.Random(f"{SEED}-replay-{k}"))


class CardError(ValueError):
    pass


def register(work):
    """data/dataset_info.json: 파일이 없어진 항목은 지우고, 단계 데이터셋을 sNN_<이름> 으로도 등록
    (file_name 'stage_NN/…' → dataset_dir 하나로 여러 단계를 섞어 학습, num_samples 는 학습 쪽에서)."""
    d = work / "data"
    f = d / "dataset_info.json"
    info = {n: e for n, e in (json.loads(read(f)) if f.exists() else {}).items() if (d / e.get("file_name", "")).is_file()}
    for t in sorted(d.glob("stage_*/*.turns.jsonl")):
        info[f"s{t.parent.name[6:]}_{t.name[:-len('.turns.jsonl')]}"] = {
            "file_name": t.relative_to(d).as_posix(), "formatting": "sharegpt", "columns": {"messages": "messages"}, "tags": LF_TAGS}
    write(f, json.dumps(info, ensure_ascii=True, indent=2))  # LlamaFactory 가 cp949 로 열어도 읽히게


def derive(text, stages, work, allow=(), aug=None, replay=None, size=CHUNK_CHARS):
    """용어 → 카드 → (aug 훅: aug/ 를 채움) → 데이터(Tier 2 단계별 + Tier 1 합본·dev) → (일반 대화 재생).
    카드는 기존 산출물을 지우기 전에 모두 만들어 보고, 넘치는 것이 있으면 전부 모아 CardError(아무것도 지우지 않음).
    replay = (원본 경로, Tier 1 턴 수, Tier 2 배율). ({용어: first_stage}, aug 성공 여부) 반환."""
    n, bs = len(stages), bounds(stages, len(text))
    snaps = [Personas.model_validate_json(read(work / "personas" / f"{sk(k)}.json")) for k in range(1, n + 1)]
    leds = [Ledger.model_validate_json(read(work / "ledgers" / f"{sk(k)}.json")) for k in range(1, n + 1)]
    proposed = {}  # 후보 → 처음 제안된 단계. 별칭은 친족어·일반어가 섞여 있어 빼고, 원장 terms 에 오른 것만 씀
    for k in range(n, 0, -1):
        proposed.update({t: k for t in leds[k - 1].terms} | {p.name: k for p in snaps[k - 1].characters})
    terms, review = first_stages(text, stages, proposed, allow)

    cards, errs = {}, []  # (인물, k) → (Persona, 카드)
    for k, (a, b) in enumerate(bs, 1):
        for p in snaps[k - 1].characters:
            if appeared(p, text[:b]):  # 아직 등장 전이면 카드 없음
                try:
                    cards[p.name, k] = p, stage_card(p, k, stages[k - 1]["title"], leds[k - 1])
                except CardError as e:  # 토큰 상한만. 원장 단계 불일치·미래 사실은 그대로 올라감(페르소나 줄이기로 못 고침)
                    errs.append(str(e))
    if errs:
        raise CardError("카드 토큰 상한 초과(personas/sNN.json 의 summary·speech_style 을 줄이세요):\n  " + "\n  ".join(errs))

    for d in [work / "terms", work / "stage_cards", work / "audit", *(work / "data").glob("stage_*")]:
        shutil.rmtree(d, ignore_errors=True)
    for f in (work / "data").glob("*_t1*"):  # <인물>_t1*, replay_t1.*
        f.unlink()
    write(work / "terms" / "all.json", json.dumps(terms, ensure_ascii=False, indent=1))
    write(work / "audit" / "term_review.json", json.dumps(review, ensure_ascii=False))
    for k in range(1, n + 1):
        write(work / "terms" / f"{sk(k)}.json", json.dumps(future(terms, k), ensure_ascii=False, indent=1))
    for (name, k), (_, card) in cards.items():
        write(work / "stage_cards" / name / f"{sk(k)}.txt", card)
    ok = aug(work, stages, cards, leds, terms) if aug else True

    nch = Counter(k for k, _, _ in stage_chunks(text, stages, size))
    t1, t2n, scenes = {}, {}, {}
    for (name, k), (p, card) in cards.items():
        if k not in scenes:  # 지금 청크 번호의 파일만 (예전 경계의 남은 파일은 읽지 않음)
            fs = [work / f"stage_{k:02d}" / "scenes" / f"{sk(k)}_{i:05d}.json" for i in range(nch[k])]
            scenes[k] = [Scene(**s) for f in fs if f.exists() for s in json.loads(read(f))["scenes"]]
        layers = {"voice": [r for r in (voice_sample(sc, p, card, k) for sc in scenes[k]) if r]}
        for lay in LAYERS[1:]:
            f = work / "aug" / f"stage_{k:02d}" / f"{name}_{lay}.jsonl"
            layers[lay] = [json.loads(x) for x in read(f).splitlines() if x.strip()] if f.exists() else []
            if any(r.get("stage") != k or r.get("layer") != lay for r in layers[lay]):
                raise ValueError(f"{f}: stage/layer 가 파일 위치와 다름")
        layers = {lay: [r for r in map(fit, rows) if r] for lay, rows in layers.items()}
        # Tier 1 후보 = voice(상한) + boundary + relation. dev 는 여기서 먼저 뽑아 Tier 1·Tier 2 어디에도 안 넣음
        cand = cap(layers["voice"], VOICE_CAP, random.Random(f"{SEED}-{name}-{k}")) + layers["boundary"] + layers["relation"]
        dev = random.Random(f"{SEED}-{name}-{k}-dev").sample(cand, round(len(cand) * DEV_FRAC))
        held = set(map(id, dev))
        for lay, rows in layers.items():
            if rows := [r for r in rows if id(r) not in held]:
                write_dataset(work / "data" / f"stage_{k:02d}", f"{name}_{lay}", rows)
                if lay != "voice":
                    t2n[k] = t2n.get(k, 0) + sum(map(n_turns, rows))
        t = t1.setdefault(name, ([], []))
        t[0].extend(r for r in cand if id(r) not in held)
        t[1].extend(dev)
    for name, (train, dev) in t1.items():
        write_dataset(work / "data", f"{name}_t1", train)
        if dev:
            write_dataset(work / "data", f"{name}_t1_dev", dev)
        print(f"[data] {name}: Tier1 {len(train)}개 + dev {len(dev)}개 (dev 는 Tier 2 에서도 뺌)")
    if replay:
        src, n1, frac = replay
        convs = [r for r in map(fit, [json.loads(x) for x in read(src).splitlines() if x.strip()]) if r]
        rx = stage_rx(terms)
        got = {}
        for d, name, rows in [(work / "data", "replay_t1", replay_rows(convs, n1, 0, rx))] + [
                (work / "data" / f"stage_{k:02d}", "replay", replay_rows(convs, round(m * frac), k, rx)) for k, m in t2n.items()]:
            if rows:
                write_dataset(d, name, rows)
            got[name] = got.get(name, 0) + sum(map(n_turns, rows))
        print(f"[replay] {src}: 대화 {len(convs)}개 → Tier1 {got.get('replay_t1', 0)}/{n1}턴, "
              f"Tier2 단계별 ×{frac} 합 {got.get('replay', 0)}턴")
    register(work)
    return terms, ok


# ---------- 누출 감사 ----------
def stage_rx(terms):
    """{k: first_stage > k 인 용어 정규식(긴 것 먼저) 또는 None}, k = 0..마지막 단계."""
    def rx(fut):
        return re.compile("|".join(map(re.escape, sorted(fut, key=len, reverse=True)))) if fut else None
    return {k: rx(future(terms, k)) for k in range(max(terms.values(), default=0) + 1)}


def leaks(row, rx):
    """[(role, 용어, 내용)]: system·assistant·user 턴의 미래 용어. 예외: boundary 층 user 턴(미래를 묻는 질문),
    replay 층 system(소설과 무관한 원본 챗봇 카드. 인물 이름이 겹치면 Tier 1 재생이 통째로 비던 문제)."""
    p = rx.get(row["stage"])
    skip = {"boundary": "user", "replay": "system"}.get(row["layer"])
    return [(m["role"], h.group(0), m["content"]) for m in row["messages"] if p
            and m["role"] != skip and (h := p.search(m["content"]))]


def audit(work, terms):
    """카드, 모든 system·assistant 턴, user 턴(boundary 층 제외)에 first_stage > k 용어가 있으면 적중.
    system 이 stage_cards 파일과 바이트가 다르면 적중(replay 층 제외). audit/hits.json + 5% 표본 audit/spotcheck.jsonl."""
    hits, rows, rx = [], [], stage_rx(terms)
    for f in sorted((work / "stage_cards").glob("*/s*.txt")):
        k = int(f.stem[1:])
        if rx.get(k) and (m := rx[k].search(s := read(f))):
            hits.append({"where": f.relative_to(work).as_posix(), "stage": k, "term": m.group(0), "text": s[:200]})
    d = work / "data"
    mine = {*d.glob("stage_*/*.jsonl"), *d.glob("*_t1.jsonl"), *d.glob("*_t1_dev.jsonl"), *d.glob("replay_t1.jsonl")}
    mine = sorted(f for f in mine if not f.name.endswith(".turns.jsonl"))
    if other := sorted(f.name for f in d.glob("*.jsonl") if f not in mine and not f.name.endswith(".turns.jsonl")):
        print(f"  ! data/ 의 비단계 데이터 {other} 는 감사하지 않음(extract_personas.py 산출물, 본문 전체 카드). 단계 학습에 쓰지 말 것")
    for f in mine:
        rel, char = f.relative_to(work).as_posix(), re.sub(r"_(?:voice|boundary|relation|t1_dev|t1)$", "", f.stem)
        for j, line in enumerate(read(f).splitlines(), 1):
            r = json.loads(line)
            if not isinstance(r.get("stage"), int) or r.get("layer") not in (*LAYERS, "replay"):
                hits.append({"where": f"{rel}:{j}", "stage": -1, "term": "<비단계 데이터>", "text": line[:200]})
                continue
            k, card_f = r["stage"], work / "stage_cards" / char / f"{sk(r['stage'])}.txt"
            if r["layer"] != "replay" and (r["messages"][0]["role"] != "system" or not card_f.exists()
                                           or r["messages"][0]["content"] != read(card_f)):
                hits.append({"where": f"{rel}:{j}", "stage": k, "term": "<system != 단계 카드>", "text": ""})
            hits += [{"where": f"{rel}:{j}:{role}", "stage": k, "term": t, "text": s[:200]} for role, t, s in leaks(r, rx)]
            if f.parent.name.startswith("stage_"):
                rows.append({"file": rel, "line": j, **r})
    spot = random.Random(SEED).sample(rows, max(1, round(len(rows) * SPOT_FRAC))) if rows else []
    write(work / "audit" / "hits.json", json.dumps(hits, ensure_ascii=False, indent=1))
    write(work / "audit" / "spotcheck.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in spot))
    return hits


# ---------- 실행 ----------
def run(llm, text, work, chars=(), top=5, workers=3, allow_file=None, size=CHUNK_CHARS, aug=None, replay=None):
    """종료 코드: 0 깨끗함, 1 누출 적중, 2 LLM 단계 일부 실패(다시 실행하면 이어서), 3 카드 토큰 상한 초과(페르소나 수정)."""
    stages = load_stages(work / "stages.json", len(text))
    if not extract(llm, text, stages, work, chars, top, workers, size):
        print("미완료: 실패한 단계·청크가 있음. 다시 실행하면 이어서 진행")
        return 2
    allow_f = Path(allow_file) if allow_file else work / "terms_allow.txt"
    allow = {norm(one(x)) for x in read(allow_f).splitlines() if one(x)} if allow_f.exists() else set()
    try:
        terms, ok = derive(text, stages, work, allow, aug, replay, size)
    except CardError as e:
        print(e)
        return 3
    hits = audit(work, terms)
    for h in hits[:20]:
        print(f"  ! 누출 {h['where']} (s{h['stage']:02d}): {h['term']}")
    print(f"[audit] 적중 {len(hits)}건, 표본 → {work / 'audit' / 'spotcheck.jsonl'}")
    if not ok:
        print("미완료: 보강 호출 일부 실패. 다시 실행하면 이어서 진행(캐시)")
    return 1 if hits else 0 if ok else 2


# ---------- 점검 ----------
def check():
    from itertools import combinations

    from extract_personas import Persona, RawScene, RawTurn, Turn

    names = ["하루", "민준", "소라"]
    novel = ("제1장 만남\n" + "하루가 말했다. “안녕, 여기는 처음이야?”\n민준이 답했다. “응, 오늘 이사 왔어.”\n" * 3
             + "제2장 장부\n소라가 웃었다. “나도 끼워 줘.”\n민준이 혼자 중얼거렸다. “비밀 장부는 서랍에 있어.”\n"
             + "하루가 물었다. “둘이 무슨 얘기 해?”\n소라가 답했다. “그냥 수다.”\n"
             + "제3장 열쇠\n하루가 외쳤다. “별의열쇠를 찾았어!”\n민준이 놀랐다. “별의열쇠라고?”\n")
    calls, prompts = [], []

    def stub(system, user, schema):
        """입력에 보이는 낱말·대사를 그대로 되풀이 → 입력 범위 밖 내용이 나오면 곧 누출."""
        calls.append(schema.__name__)
        prompts.append(user)
        body = user.split("<본문>")[-1].split("<이번 단계 본문>")[-1]
        seen = [n for n in names if n in user]
        words = sorted(set(re.findall(r"[가-힣]{2,}", body)))
        if schema is Personas:
            return Personas(characters=[Persona(
                name=n, aliases=[], summary="테스트 인물.", age_gender="", appearance="", personality=words, background="",
                motivation="오늘을 잘 넘기기", likes=[], dislikes=[], speech_style="해체",
                catchphrases=[q for x in user.splitlines() if x.startswith(n) for q in re.findall(r"“([^”]*)”", x)],
                relationships=[]) for n in seen])
        if schema is RawScenes:
            turns = [RawTurn(speaker=next((n for n in names if n in line[:m.start()]), "?"), quote=int(m.group(1)), action="")
                     for line in body.splitlines() for m in re.finditer(r"\[(\d+)\]", line)]
            return RawScenes(scenes=[RawScene(situation=" ".join(words[:3]), turns=turns)])
        if schema is LedgerOut:
            return LedgerOut(
                facts=[Fact(text=x.strip(), known_by=[n for n in names if n in x], visibility="public")
                       for x in body.splitlines() if "“" in x], learned=[],
                relationships=[Relationship(a=a, b=b, a_calls_b=b, b_calls_a=a, level_ab="해체", level_ba="해체", trust_ab="보통",
                                            trust_ba="보통", a_knows_b_name=True, b_knows_a_name=True)
                               for a, b in combinations(seen, 2)],
                terms=words)

    # 단계 제안·검증
    st = propose_stages(novel, 30)
    assert [(s["id"], s["title"]) for s in st] == [(1, "제1장 만남"), (2, "제2장 장부"), (3, "제3장 열쇠")], st
    assert st[0]["start"] == 0 and novel[st[2]["start"]:].startswith("제3장")
    plain = "".join(f"{i}번째 줄입니다.\n" for i in range(100))
    eq = propose_stages(plain, 4)
    assert len(eq) == 4 and all(plain[s["start"] - 1] == "\n" for s in eq[1:]), eq  # 줄 경계
    para = "".join(f"{i}번째 문단 첫 줄.\n둘째 줄.\n\n" for i in range(20))
    assert all(para[s["start"] - 2:s["start"]] == "\n\n" for s in propose_stages(para, 4)[1:])  # 빈 줄이 있으면 문단 경계
    assert [s["start"] for s in propose_stages("\n".join(f"제{i}장" for i in range(1, 61)), 30)][:2] == [0, 8]  # 60장 → 30단계
    d = Path(tempfile.mkdtemp())
    for bad in ([{"id": 1, "start": 5, "title": "a"}], [{"id": 1, "start": 0, "title": "a"}, {"id": 2, "start": 0, "title": "b"}],
                [{"id": 1, "start": 0, "title": "a"}, {"id": 2, "start": 10**6, "title": "b"}], [{"id": 2, "start": 0, "title": "a"}]):
        write(d / "bad.json", json.dumps(bad))
        try:
            load_stages(d / "bad.json", len(novel))
            raise AssertionError(bad)
        except ValueError:
            pass

    # 청크는 경계를 넘지 않음
    bs = bounds(st, len(novel))
    pieces = stage_chunks(novel, st, 60)
    assert len(pieces) > len(st)
    for k, (a, b) in enumerate(bs, 1):
        mine = [c for kk, _, c in pieces if kk == k]
        assert all(c in novel[a:b] for c in mine) and "".join(mine) == novel[a:b]
        assert k == 3 or not any("별의열쇠" in c for c in mine)

    # 태그 형식
    assert tags("비 오는 밤.\n", ["민준", "소라"], {"관계": "친구", "감정": "서운함"}, ["별의열쇠"]) == \
        "(상황: 비 오는 밤.)\n(상대: 민준, 소라)\n(상태: 관계=친구, 감정=서운함)\n(아직 모르는 것: 별의열쇠)"
    assert tags() == "" and tags(partners=["민준"]) == "(상대: 민준)"

    # 전체 파이프라인 (스텁)
    work = d / "novel"
    write(work / "stages.json", json.dumps(st, ensure_ascii=False))
    assert run(stub, novel, work, workers=2, size=60) == 0
    n_calls = len(calls)
    terms = json.loads(read(work / "terms" / "all.json"))
    assert terms["별의열쇠를"] == 3 and terms["소라가"] == 2 and terms["하루가"] == 1
    assert "별의열쇠를" in json.loads(read(work / "terms" / "s02.json")) and json.loads(read(work / "terms" / "s03.json")) == []
    early = [f for f in work.rglob("*") if f.is_file() and not f.is_relative_to(work / "terms") and (
        re.search(r"(?:^|[/_])s0[12](?:[_.]|$)|stage_0[12]", f.relative_to(work).as_posix()))]
    assert len(early) > 10, early
    assert not [f for f in early if "별의열쇠" in read(f)]                         # 1·2단계 산출물에 3단계 용어 없음
    assert "별의열쇠" in read(work / "ledgers" / "s03.json") and "별의열쇠" in read(work / "stage_cards" / "하루" / "s03.txt")  # 스텁은 되풀이함
    for f in (work / "data").glob("*_t1*.jsonl"):
        assert all("별의열쇠" not in json.dumps(r, ensure_ascii=False) for r in map(json.loads, read(f).splitlines())
                   if r["stage"] < 3)
    assert not (work / "stage_cards" / "소라" / "s01.txt").exists() and (work / "stage_cards" / "소라" / "s02.txt").exists()
    assert "비밀 장부" not in read(work / "stage_cards" / "하루" / "s02.txt")      # 그 자리에 없던 사실은 싣지 않음
    assert "비밀 장부" in read(work / "stage_cards" / "민준" / "s02.txt").split("\n\n")[1]   # 아는 일에는 실림
    card = (work / "stage_cards" / "하루" / "s01.txt").read_bytes()
    assert b"\r" not in card and card.decode() == card.decode().strip()
    assert card.decode().split("\n\n")[1].startswith("[현재 시점] 제1장 만남") and UNKNOWN_LINE.format(name="하루").encode() in card
    row = json.loads(read(work / "data" / "stage_01" / "하루_voice.jsonl").splitlines()[0])
    assert row["stage"] == 1 and row["layer"] == "voice" and row["messages"][0]["content"] == card.decode()
    assert row["messages"][1]["content"].startswith("(상황: ") and "(상대: 민준)" in row["messages"][1]["content"].split("\n")
    turn = json.loads(read(work / "data" / "stage_01" / "하루_voice.turns.jsonl").splitlines()[0])
    assert turn["stage"] == 1 and turn["layer"] == "voice" and turn["messages"][-1]["role"] == "assistant"
    info = (work / "data" / "stage_01" / "dataset_info.json").read_bytes()
    assert info.isascii() and set(json.loads(info)) == {"하루_voice", "민준_voice"}
    assert (work / "data" / "하루_t1.turns.jsonl").exists() and (work / "audit" / "spotcheck.jsonl").read_text(encoding="utf-8")

    # 이어하기: 있는 파일은 건너뜀
    sc = sorted((work / "stage_02" / "scenes").glob("*.json"))[0]
    sc.write_text(json.dumps({"scenes": []}), encoding="utf-8")
    assert run(stub, novel, work, workers=2, size=60) == 0 and len(calls) == n_calls
    assert json.loads(read(sc)) == {"scenes": []}
    (work / "ledgers" / "s03.json").unlink()
    assert run(stub, novel, work, workers=2, size=60) == 0 and calls[n_calls:] == ["LedgerOut"]

    # 지금 청크 번호 밖의 남은 장면 파일은 읽지 않음. data/ 의 비단계(옛) 파일은 감사가 건너뜀. 없는 파일 항목은 dataset_info 에서 빠짐
    write(work / "stage_01" / "scenes" / "s01_00099.json", json.dumps({"scenes": [Scene(situation="", turns=[
        Turn(speaker="민준", kind="speech", text="남은파일"), Turn(speaker="하루", kind="speech", text="남은파일대사")]).model_dump()]}))
    write(work / "data" / "민준.jsonl", json.dumps({"messages": [{"role": "user", "content": "x"}]}) + "\n")
    info_f = work / "data" / "dataset_info.json"
    write(info_f, json.dumps({**json.loads(read(info_f)), "gone": {"file_name": "gone.turns.jsonl"}}))
    assert run(stub, novel, work, size=60) == 0 and "남은파일대사" not in read(work / "data" / "stage_01" / "하루_voice.jsonl")
    info = json.loads(read(info_f))
    assert "gone" not in info and info["s01_하루_voice"]["file_name"] == "stage_01/하루_voice.turns.jsonl" and "하루_t1" in info
    (work / "data" / "민준.jsonl").unlink()

    # dev 는 Tier 1 과 Tier 2 어디에도 없음
    c1 = read(work / "stage_cards" / "하루" / "s01.txt")
    write(work / "aug" / "stage_01" / "하루_boundary.jsonl", "".join(json.dumps({"stage": 1, "layer": "boundary", "messages": [
        {"role": "system", "content": c1}, {"role": "user", "content": f"질문 {i}"}, {"role": "assistant", "content": f"대답 {i}"}]},
        ensure_ascii=False) + "\n" for i in range(30)))
    assert run(stub, novel, work, size=60) == 0
    dev = [x for x in read(work / "data" / "하루_t1_dev.jsonl").splitlines()]
    rest = {x for f in [*(work / "data").glob("stage_*/*.jsonl"), work / "data" / "하루_t1.jsonl"] for x in read(f).splitlines()}
    assert dev and not set(dev) & rest, dev
    shutil.rmtree(work / "aug")

    # 감사: 심어 둔 누출을 잡음. boundary 층은 user 질문에만 미래 용어 허용
    c1 = read(work / "stage_cards" / "하루" / "s01.txt")

    def plant(lay, user, reply):
        aug = work / "aug" / "stage_01"
        shutil.rmtree(work / "aug", ignore_errors=True)
        write(aug / f"하루_{lay}.jsonl", json.dumps({"stage": 1, "layer": lay, "messages": [
            {"role": "system", "content": c1}, {"role": "user", "content": user},
            {"role": "assistant", "content": reply}]}, ensure_ascii=False) + "\n")
        return run(stub, novel, work, size=60)

    assert plant("relation", "안녕", "별의열쇠를 알아?") == 1
    assert json.loads(read(work / "audit" / "hits.json"))[0]["term"] == "별의열쇠를"
    assert plant("boundary", "별의열쇠를 알아?", "그게 뭔데? 처음 들어.") == 0
    assert plant("boundary", "별의열쇠를 알아?", "별의열쇠를 말하는 거야?") == 1
    assert plant("relation", "소라가 누구야?", "몰라.") == 1                         # relation 층 user 도 검사
    shutil.rmtree(work / "aug")
    assert run(stub, novel, work, size=60) == 0

    # 토큰 상한: 결정적으로 줄이고, 줄일 게 없으면 오류
    led = Ledger.model_validate_json(read(work / "ledgers" / "s01.json"))
    p = Persona(name="하루", aliases=[], summary="테스트.", age_gender="", appearance="", personality=["밝음"] * 50,
                background="", motivation="", likes=[], dislikes=[], speech_style="해체",
                catchphrases=[f"말버릇 {i}번은 이렇게 길다" for i in range(200)], relationships=[])
    c = stage_card(p, 1, "제1장 만남", led)
    core, stage = c.split("\n\n")
    assert ntok(core) <= CORE_MAX and "말버릇 0번" in core and "말버릇 199번" not in core
    assert c == stage_card(p, 1, "제1장 만남", led)
    many = led.model_copy(update={"facts": [LedgerFact(id=f"x{i}", stage=1, text=f"사건 {i}번이 일어났다.", known_by=["하루"],
                                                       visibility="public") for i in range(300)]})
    stage = stage_card(p, 1, "제1장 만남", many).split("\n\n")[1]
    assert ntok(stage) <= STAGE_MAX and "사건 299번" in stage and "사건 0번이" not in stage   # 오래된 사실부터 버림
    goal = p.model_copy(update={"motivation": " ".join(f"목표 {i}번 문장이다." for i in range(200))})
    stage = stage_card(goal, 1, "제1장 만남", many).split("\n\n")[1]  # 긴 목표가 사실을 밀어내지 않음
    assert ntok(stage) <= STAGE_MAX and "[지금의 목표] 목표 0번 문장이다." in stage and "목표 1번" not in stage and "사건 299번" in stage
    for bad in [p.model_copy(update={"summary": "아주 긴 소개 " * 200}), many.model_copy(update={"stage": 2})]:
        try:
            stage_card(bad if isinstance(bad, Persona) else p, 1, "제1장 만남", bad if isinstance(bad, Ledger) else led)
            raise AssertionError("상한 초과가 통과함")
        except ValueError:
            pass

    # 말투가 길면 문장 끝부터 버림(1인칭·말투 등급이 있는 첫 문장은 남김). 실제 페르소나(엑사, 말투 233토큰)도 들어감
    sp = p.model_copy(update={"speech_style": "1인칭 '나', 해체. " + " ".join(f"{i}번째 말버릇 설명 문장이다." for i in range(80))})
    core = stage_card(sp, 1, "제1장 만남", led).split("\n\n")[0]
    assert ntok(core) <= CORE_MAX and "- 말투: 1인칭 '나', 해체. 0번째" in core and "79번째" not in core
    real = Path(__file__).with_name("work") / "exa_story" / "personas.json"
    for rp in Personas.model_validate_json(read(real)).characters if real.exists() else []:
        assert ntok(stage_card(rp, 1, "1단계", led).split("\n\n")[0]) <= CORE_MAX
    assert (ro("민준"), ro("하루"), ro("엑사"), ro("미할")) == ("으로서", "로서", "로서", "로서")
    assert "항상 민준으로서 대사와" in read(work / "stage_cards" / "민준" / "s01.txt")

    # 원장 learned: 이전 사실의 known_by 를 사본에서만 넓힘
    out = LedgerOut(facts=[], learned=[Learned(id=led.facts[0].id, who=["소라"])], relationships=[], terms=[])
    led2 = fold_ledger(lambda *_: out, "본문", led, 2, "")
    assert "소라" in led2.facts[0].known_by and "소라" not in led.facts[0].known_by

    # first_stage = max(본문 첫 등장, 제안 단계): 앞 단계 일반어 속 '보라' 가 너무 이르게 잡히지 않음
    bt = "저기를 보라.\n" * 3 + "보라가 처음 나타났다.\n"
    fs, rv = first_stages(bt, [{"start": 0}, {"start": bt.index("보라가")}], {"보라": 2, "없는말": 1})
    assert fs == {"보라": 2} and rv == [["보라", 1, 2]] and future(fs, 1) == ["보라"]
    assert first_stages(norm("\u1112\u1161\u1105\u116e\u200b가"), [{"start": 0}], {"하루가": 1})[0] == {"하루가": 1}  # NFD·폭 없는 공백

    # 컷오프: 2048 토큰을 넘는 턴은 버리고 앞부분만
    long = {"stage": 1, "layer": "voice", "messages": [{"role": "system", "content": "카드"}, {"role": "user", "content": "안녕"},
            {"role": "assistant", "content": "응."}, {"role": "user", "content": "더 말해 줘"},
            {"role": "assistant", "content": "가나다라 " * 2000}]}
    assert len(fit(long)["messages"]) == 3 and fit({**long, "messages": long["messages"][:1] + long["messages"][3:]}) is None
    rows = [{"stage": 1, "layer": "voice", "messages": [{"role": "assistant"}] * 7} for _ in range(30)]
    assert 60 <= sum(map(n_turns, cap(rows, 60, random.Random(0)))) < 67

    # --chars: 아직 등장 안 한 지정 인물은 그 단계 페르소나 호출에 넘기지 않음
    del prompts[:]
    w3 = d / "chars"
    write(w3 / "stages.json", json.dumps(st, ensure_ascii=False))
    assert run(stub, novel, w3, chars=["하루", "소라"], size=60) == 0
    pp = [u for u in prompts if u.startswith("대상 인물")]
    assert pp[0].startswith("대상 인물: 하루\n") and pp[1].startswith("대상 인물: 하루, 소라\n"), pp[:2]

    # stages.json 을 고치면 바뀐 단계의 장면, 처음 바뀐 단계부터 페르소나·원장을 다시 (2단계에 3장이 섞였다가 분리)
    w2 = d / "edit"
    write(w2 / "stages.json", json.dumps(st[:2], ensure_ascii=False))
    assert run(stub, novel, w2, size=60) == 0 and "별의열쇠" in read(w2 / "personas" / "s02.json")
    write(w2 / "stages.json", json.dumps(st, ensure_ascii=False))
    c0 = len(calls)
    assert run(stub, novel, w2, size=60) == 0 and calls[c0:].count("Personas") == 2 and calls[c0:].count("LedgerOut") == 2
    early = [f for f in w2.rglob("*") if f.is_file() and re.search(r"(?:^|[/_])s0[12](?:[_.]|$)|stage_0[12]", f.relative_to(w2).as_posix())
             and not f.is_relative_to(w2 / "terms")]
    assert early and not [f for f in early if "별의열쇠" in read(f)]
    try:  # 본문 앞부분을 지우면(start 는 그대로, 그 자리 글자가 다름) 멈춤
        run(stub, novel[6:], w2, size=60)
        raise AssertionError("본문 변경이 통과함")
    except SystemExit:
        pass
    shutil.rmtree(d)  # 통과하면 점검용 폴더 지움 (실패하면 남김)
    print("OK")


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["propose", "build"])
    ap.add_argument("text", nargs="?", help="UTF-8 소설 텍스트 파일")
    ap.add_argument("--n", type=int, default=30, help="propose: 단계 수 (장 제목이 없을 때 n등분, 많을 때 n개로 묶음)")
    ap.add_argument("--force", action="store_true", help="propose: 기존 stages.json 덮어쓰기")
    ap.add_argument("--chars", default="", help="쉼표로 구분한 인물 이름")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--workers", type=int, help="동시 호출 수 (기본: api 8, claude-code 3)")
    ap.add_argument("--backend", choices=["api", "claude-code"], default="claude-code")
    ap.add_argument("--allow", help="용어에서 뺄 일반어 목록 (기본 work/<책>/terms_allow.txt)")
    ap.add_argument("--replay", default=str(ROOT / "data" / "exa.jsonl"), help="일반 대화 재생 원본, 대화 단위 *.jsonl (없으면 건너뜀)")
    ap.add_argument("--replay-n", type=int, default=500, help="Tier 1 재생 턴 수 (0 이면 끔)")
    ap.add_argument("--replay-frac", type=float, default=0.5, help="Tier 2 단계별 재생 = 그 단계 boundary+relation 턴 × 이 값")
    ap.add_argument("--check", action="store_true")
    return ap


def main(a=None, make_aug=None):
    """make_aug(args, llm, workers) → derive 의 aug 훅 (stage_aug.py 가 씀)."""
    a = a or parser().parse_args()
    ap = parser()
    if a.check:
        return check()
    if not (a.cmd and a.text):
        ap.error("propose|build 와 텍스트 파일을 지정하세요")
    text = norm(read(a.text))  # propose·build 모두 같은 정규화 → stages.json 의 위치가 맞음
    work = Path(a.work) / Path(a.text).stem
    if a.cmd == "propose":
        f = work / "stages.json"
        if f.exists() and not a.force:
            sys.exit(f"{f} 가 이미 있음 (덮어쓰려면 --force)")
        st = propose_stages(text, a.n)
        write(f, json.dumps(st, ensure_ascii=False, indent=1))
        for (s, e), x in zip(bounds(st, len(text)), st):
            print(f"  {x['id']:>3} {s:>9}  {e - s:>8}자  {x['title'][:30]}  | {one(text[s:s + 40])}")
        return print(f"→ {f} ({len(st)}단계). 확인·수정한 뒤 build")
    client = None
    if a.backend == "api":
        import anthropic
        client = anthropic.Anthropic()
    llm = lambda s, u, schema: ask(client, s, u, schema)  # noqa: E731
    chars = [c.strip() for c in a.chars.split(",") if c.strip()]
    workers = a.workers or (8 if client else 3)
    replay = None
    if a.replay and Path(a.replay).exists():
        replay = (Path(a.replay), a.replay_n, a.replay_frac)
    elif a.replay:
        print(f"[replay] {a.replay} 없음 → 건너뜀")
    aug = make_aug(a, llm, workers) if make_aug else None
    sys.exit(run(llm, text, work, chars, a.top, workers, a.allow, aug=aug, replay=replay))


if __name__ == "__main__":
    main()
