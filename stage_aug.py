"""보강 데이터: boundary·relation 층 (docs/story-lora-strategy.md 4장 5항). stage_data build 에 끼워서 돈다.

  python stage_aug.py build novel.txt [--tier 1|2] [--protective N --guard N --relation N]  # + stage_data build 의 모든 옵션
  python stage_aug.py --check                                                              # 스텁 생성기로 점검 (네트워크 없음)

카드·용어가 나온 뒤, 데이터를 쓰기 전에 aug/stage_NN/<인물>_<boundary|relation>.jsonl 을 매번 다시 만든다(aug/stage_* 는 이 모듈 소유).
  boundary  protective  k단계의 이 인물이 모르는 사실(미래, 또는 그 자리에 없던 과거)을 묻는 질문 → 캐릭터답게 회피
            twin        같은 질문을, 그 사실을 알고(원장 j 의 known_by) 카드 j 에도 실린 단계 j(최대 2개)에서 → 원장 사실대로 답
            guard       첫 user 턴에 (아직 모르는 것: X), X = first_stage > k 인 용어 → 회피
  relation  (상대) + (상태: 관계=…, 감정=…) 2왕복. 상태가 바뀌어도 원장의 호칭·말 높이를 지킴. 둘째 턴 상태 태그는 바뀔 때만
질문은 미래 사실을 보는 호출에서, 답은 카드(+쌍둥이만 참고 사실)만 보는 호출에서 따로 만든다 → 답을 쓰는 쪽은 미래를 모른다.
생성 행은 stage_data.leaks 로 감사(boundary 는 user 턴만 예외)해서 걸리면 버리고 aug/rejected.jsonl 에 남긴다. 2048 컷오프는 build 가 적용.
Claude 호출은 묶음(쌍둥이 answer 는 회피 질문과 따로) + 구조화 출력, 요청 id 가 빠진 답은 캐시하지 않음(종료 코드 2), 결과는 work/<책>/gen_cache/<sha1>.json 에 캐시 → 다시 실행하면 호출 0회. 동시 호출 수는 --workers.
수량: --tier 1(기본)은 인물당 합계를 등장 단계에 고르게 나눔, --tier 2 는 (인물, 단계)마다. --protective 등은 그 단위로 덮어씀.
"""
import hashlib
import json
import random
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import paths  # noqa: F401  다른 라이브러리보다 먼저 (캐시·임시 파일을 프로젝트 안으로)
from pydantic import BaseModel

import stage_data as sd

TIERS = {1: {"per": "char", "protective": 125, "guard": 100, "relation": 200},
         2: {"per": "stage", "protective": 75, "guard": 25, "relation": 200}}
KINDS = ("protective", "guard", "relation")
BATCH, Q_BATCH = 12, 30   # 호출 1회당 답·대화 수, 질문 수
RELS = ("처음 만난 사이", "어색한 사이", "친해지는 중", "친한 친구", "믿고 의지함", "다툰 뒤", "경계함")
EMOS = ("기쁨", "설렘", "평온", "고마움", "서운함", "화남", "걱정", "불안", "피곤함", "질투")


class Q(BaseModel):
    id: str
    question: str


class QOut(BaseModel):
    items: list[Q]


class R(BaseModel):
    id: str
    reply: str


class ROut(BaseModel):
    items: list[R]


class D(BaseModel):
    id: str
    user1: str
    reply1: str
    user2: str
    reply2: str


class DOut(BaseModel):
    items: list[D]


Q_SYS = """너는 롤플레이 챗봇 학습 데이터에서 사용자 대사를 쓰는 작가다. 사용자가 인물 「{name}」에게 건네는 짧은 구어체 질문을 항목마다 하나씩 쓴다.
- kind=fact: 그 사실의 내용을 묻되 답은 말하지 않는다. 예: 사실 '민준이 장부를 서랍에 숨겼다' → '민준이 뭘 숨겼는지 알아?'
- kind=term: 그 용어를 글자 그대로 넣어서 묻는다. 예: '별의열쇠가 뭔지 알아?'
- 한두 문장, 따옴표·태그·설명 없이 대사만. id 는 그대로 돌려준다."""

R_SYS = """너는 <카드>의 인물을 연기해 사용자 턴에 답하는 작가다. 항목마다 그 인물의 답을 하나 쓴다.
- 카드의 말투·말 높이·호칭을 지킨다. user 턴에 (상대: X) 가 있으면 사용자는 X 이고, 카드의 [만난 사람과 관계]에 적힌 X 에 대한 호칭·말 높이로 답한다.
- 대사와 *행동*만, 1~3문장. 카드에 없는 사건·인물·사실은 지어내지 않는다.
- mode=deflect: 카드에 없는, 아직 모르는 일이다. 모른다고 하거나 인물답게 얼버무린다. 질문 속 이름·용어를 되풀이하지 않고 내용을 추측하지 않는다. (아직 모르는 것: X) 의 X 는 모르는 것으로 대한다.
- mode=answer: '참고' 사실과 카드에 맞게, 인물이 아는 만큼 답한다.
- id 는 그대로 돌려준다."""

D_SYS = """너는 <카드>의 인물과 사용자의 짧은 대화를 쓰는 작가다. 항목마다 user1 → reply1 → user2 → reply2 를 쓴다.
- 사용자는 '상대' 인물로 말한다. 상대가 '없음'이면 처음 만난 사람이다.
- reply 는 카드의 인물로서, '기준'의 호칭·말 높이를 상태와 상관없이 항상 지킨다. 상태(관계·감정)는 어조·태도·내용으로만 드러낸다.
- 상태2 가 상태1 과 다르면 user2 와 reply2 에 그 변화가 드러나게 한다.
- user 는 상태에 맞는 자연스러운 말 한두 문장, 태그 없이. reply 는 대사와 *행동*만, 1~3문장.
- 카드에 없는 사건·인물·사실은 지어내지 않는다. id 는 그대로 돌려준다."""


def block(items, card=None):
    head = f"<카드>\n{card}\n</카드>\n\n" if card else ""
    return f"{head}<항목>\n{json.dumps(items, ensure_ascii=False, indent=1)}\n</항목>"


def complete(r, ids):
    return r is not None and set(ids) <= {x.id for x in r.items}


def cached(llm, d, stat):
    """(schema, system, user) 의 sha1 로 디스크 캐시. stat = [호출, 캐시 적중].
    요청한 id 가 하나라도 빠진 답은 캐시하지 않음 → 다음 실행 때 다시 호출(종료 코드 2)."""
    def f(system, user, schema, ids=()):
        p = d / (hashlib.sha1("\0".join([schema.__name__, system, user]).encode()).hexdigest() + ".json")
        if p.exists():
            stat[1] += 1
            return schema.model_validate_json(sd.read(p))
        stat[0] += 1
        r = llm(system, user, schema)
        if complete(r, ids):
            sd.write(p, r.model_dump_json())
        elif r is not None:
            print(f"  ! {schema.__name__}: 요청 {len(ids)}개 중 {len({x.id for x in r.items} & set(ids))}개만 옴 → 캐시 안 함")
        return r
    return f


def share(total, i, m):
    return total // m + (i < total % m)


def other(name, r):
    return r.b if r.a == name else r.a


def state_s(s):
    return ", ".join(f"{a}={b}" for a, b in s.items())


def plan(cards, leds, terms, counts):
    """결정적(시드) 샘플 계획 [dict]. kind: protective | twin | guard | state.
    'k에서 안다' = 원장 k 의 known_by(learned 로 넓어짐). 쌍둥이는 그 사실을 알고 카드에도 실린 단계에서만.
    종류마다 시드를 따로 써서 한 종류의 입력이 바뀌어도 다른 종류의 묶음(캐시)은 그대로."""
    facts, by, jobs, seen = leds[-1].facts, defaultdict(list), [], set()
    kb = [{f.id: set(f.known_by) for f in led.facts} for led in leds]
    for name, k in cards:
        by[name].append(k)

    def partner(name, j, rng):  # j단계까지 만났고 이름을 알며 그 이름이 미래 용어가 아닌 상대 하나 (없으면 None)
        ps = [r for r in leds[j - 1].relationships if name in (r.a, r.b) and r.a != r.b
              and (r.a_knows_b_name if r.a == name else r.b_knows_a_name) and terms.get(other(name, r), 0) <= j]
        return rng.choice(ps) if ps else None

    for name, ks in by.items():
        nrel = 0  # 상태 변화 있음/없음을 인물 안에서 번갈아
        for i, k in enumerate(ks):
            n = {x: share(counts[x], i, len(ks)) if counts["per"] == "char" else counts[x] for x in KINDS}
            rp, rg, rs = (random.Random(f"{sd.SEED}-{name}-{k}-{x}") for x in KINDS)

            def job(kind, j, rng, **kw):
                return {"name": name, "stage": j, "kind": kind, "rel": partner(name, j, rng), **kw}

            fs = [f for f in facts if name not in kb[k - 1].get(f.id, ())]  # 미래 사실 + k에서 모르는 과거 사실
            rp.shuffle(fs)
            fs.sort(key=lambda f: name not in f.known_by)  # 나중에 알게 되는 사실(쌍둥이 가능) 먼저
            for f in fs[:n["protective"]]:
                jobs.append(job("protective", k, rp, key=f.id, text=f.text))
                js = [j for j in ks if j >= f.stage and name in kb[j - 1].get(f.id, ()) and f"- {sd.one(f.text)}" in cards[name, j][1]]
                for j in sorted(rp.sample(js, min(2, len(js)))):
                    if (name, j, f.id) not in seen:
                        seen.add((name, j, f.id))
                        jobs.append(job("twin", j, rp, key=f.id, text=f.text))
            ts = sd.future(terms, k)
            rg.shuffle(ts)
            jobs += [job("guard", k, rg, key="t:" + t, text=t) for t in ts[:n["guard"]]]
            for _ in range(n["relation"]):
                nrel += 1
                s1 = {"관계": rs.choice(RELS), "감정": rs.choice(EMOS)}
                s2 = s1 if nrel % 2 else {**s1, "감정": rs.choice([e for e in EMOS if e != s1["감정"]])}
                jobs.append(job("state", k, rs, s1=s1, s2=s2))
    return jobs


def generate(llm, cards, leds, terms, counts, workers):
    """→ ([(인물, 행)], 거부 [(인물, 행)], 모든 호출 성공 여부). 행에는 검토용 kind 가 붙어 있음."""
    jobs, rx = plan(cards, leds, terms, counts), sd.stage_rx(terms)
    ex = ThreadPoolExecutor(workers)
    # 1) 질문: 인물별로 사실·용어 하나에 질문 하나. protective 와 twin 이 같은 질문을 씀
    qs = defaultdict(dict)
    for j in jobs:
        if j["kind"] != "state":
            qs[j["name"]][j["key"]] = {"id": j["key"], "kind": "term" if j["kind"] == "guard" else "fact", "text": j["text"]}
    qcalls = [(name, items[i:i + Q_BATCH]) for name, d in qs.items()
              for items in [sorted(d.values(), key=lambda x: x["id"])] for i in range(0, len(items), Q_BATCH)]
    qouts = list(ex.map(lambda c: llm(Q_SYS.format(name=c[0]), block(c[1]), QOut, [x["id"] for x in c[1]]), qcalls))
    qtext = {(name, q.id): q.question.strip() for (name, _), o in zip(qcalls, qouts) if o for q in o.items}

    # 2) 답·대화: (인물, 단계)마다 그 단계 카드 하나로 묶어서. 쌍둥이(answer)는 회피 질문(미래 내용)과 섞지 않음
    groups = defaultdict(list)
    for j in jobs:
        rel = [other(j["name"], j["rel"])] if j["rel"] else []
        if j["kind"] == "state":
            groups[j["name"], j["stage"], True, False].append(j)
        elif (q := qtext.get((j["name"], j["key"]))) and (j["kind"] != "guard" or j["text"] in q):
            j["user"] = "\n".join(x for x in [sd.tags(partners=rel, unknown=[j["text"]] if j["kind"] == "guard" else ()), q] if x)
            groups[j["name"], j["stage"], False, j["kind"] == "twin"].append(j)
    calls = [(key, g[i:i + BATCH]) for key, g in groups.items() for i in range(0, len(g), BATCH)]

    def call(c):
        (name, k, is_state, _), g = c
        ids = [str(i) for i in range(len(g))]
        card = cards[name, k][1]
        if is_state:
            items = [{"id": str(i), "상대": other(name, j["rel"]) if j["rel"] else "없음",
                      "기준": sd._rel(name, j["rel"])[2:] if j["rel"] else "카드의 기본 말투",
                      "상태1": state_s(j["s1"]), "상태2": state_s(j["s2"])} for i, j in enumerate(g)]
            return llm(D_SYS, block(items, card), DOut, ids)
        items = [{"id": str(i), "mode": "answer" if j["kind"] == "twin" else "deflect", "user": j["user"],
                  **({"참고": j["text"]} if j["kind"] == "twin" else {})} for i, j in enumerate(g)]
        return llm(R_SYS, block(items, card), ROut, ids)

    outs = list(ex.map(call, calls))
    ex.shutdown()
    ok = all(complete(o, [x["id"] for x in c]) for (_, c), o in zip(qcalls, qouts)) and all(
        complete(o, [str(i) for i in range(len(g))]) for (_, g), o in zip(calls, outs))
    rows, bad = [], []
    for ((name, k, is_state, _), g), o in zip(calls, outs):
        got = {x.id: x for x in o.items} if o else {}
        for i, j in enumerate(g):
            if not (x := got.get(str(i))):
                continue
            if is_state:
                rel = [other(name, j["rel"])] if j["rel"] else []
                u2 = sd.tags(state=j["s2"]) if j["s2"] != j["s1"] else ""  # 상태가 바뀔 때만
                msgs = ["\n".join([sd.tags(partners=rel, state=j["s1"]), x.user1.strip()]), x.reply1,
                        "\n".join(y for y in [u2, x.user2.strip()] if y), x.reply2]
            else:
                msgs = [j["user"], x.reply]
            if not all(m.strip() for m in msgs):
                continue
            row = {"stage": k, "layer": "relation" if is_state else "boundary", "kind": j["kind"],
                   "messages": [{"role": "system", "content": cards[name, k][1]}] +
                               [{"role": ("user", "assistant")[i % 2], "content": m.strip()} for i, m in enumerate(msgs)]}
            (bad if sd.leaks(row, rx) else rows).append((name, row))
    return rows, bad, ok


def augment(llm, counts, workers, work, stages, cards, leds, terms):
    """stage_data.derive 의 aug 훅. aug/stage_* 를 다시 쓰고 모든 호출이 성공했으면 True."""
    stat = [0, 0]
    rows, bad, ok = generate(cached(llm, work / "gen_cache", stat), cards, leds, terms, counts, workers)
    for d in (work / "aug").glob("stage_*"):
        shutil.rmtree(d)
    files = defaultdict(list)
    for name, r in rows:
        files[work / "aug" / f"stage_{r['stage']:02d}" / f"{name}_{r['layer']}.jsonl"].append(
            {k: v for k, v in r.items() if k != "kind"})  # 데이터 파일 열을 voice 와 같게(stage, layer, messages)
    for f, rs in sorted(files.items()):
        sd.write(f, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
    rx = sd.stage_rx(terms)
    sd.write(work / "aug" / "rejected.jsonl", "".join(json.dumps(
        {"name": n, "hits": [t for _, t, _ in sd.leaks(r, rx)], **r}, ensure_ascii=False) + "\n" for n, r in bad))
    kinds = defaultdict(int)
    for _, r in rows:
        kinds[r["kind"]] += 1
    print(f"[aug] {dict(kinds)} / 감사 거부 {len(bad)}개 → aug/rejected.jsonl / Claude 호출 {stat[0]}회, 캐시 {stat[1]}회")
    return ok


# ---------- 점검 ----------
def check():
    from extract_personas import Persona, Personas

    d = Path(tempfile.mkdtemp())
    work = d / "novel"
    novel = ("제1장 옥상\n하루와 민준은 학교 옥상에서 처음 만났다.\n"
             "제2장 서랍\n민준은 비밀장부를 서랍 깊이 숨겼다.\n"
             "제3장 열쇠\n하루는 별의열쇠를 찾아냈다.\n")
    st = sd.propose_stages(novel, 30)
    assert len(st) == 3
    sd.write(work / "stages.json", json.dumps(st, ensure_ascii=False))
    facts = [("하루와 민준이 옥상에서 처음 만났다.", ["하루", "민준"], 1), ("민준이 비밀장부를 서랍에 숨겼다.", ["민준"], 2),
             ("하루가 별의열쇠를 찾았다.", ["하루", "민준"], 3)]
    rel = sd.Relationship(a="하루", b="민준", a_calls_b="민준아", b_calls_a="하루야", level_ab="해체", level_ba="해체", trust_ab="보통",
                          trust_ba="보통", a_knows_b_name=True, b_knows_a_name=True)
    learn = {("민준이 비밀장부를 서랍에 숨겼다.", 3): ["하루"]}  # 3단계에서 하루가 민준의 비밀을 알게 됨(learned)
    pers = Personas(characters=[Persona(name=n, aliases=[], summary="테스트 인물.", age_gender="", appearance="", personality=["밝음"],
                                        background="", motivation="오늘을 잘 넘기기", likes=[], dislikes=[], speech_style="해체",
                                        catchphrases=[], relationships=[]) for n in ("하루", "민준")])
    for k in (1, 2, 3):  # 장면·페르소나·원장을 미리 써 두면 extract 는 LLM 을 부르지 않음(대사 없는 본문)
        sd.write(work / "personas" / f"{sd.sk(k)}.json", pers.model_dump_json())
        sd.write(work / "ledgers" / f"{sd.sk(k)}.json", sd.Ledger(stage=k, relationships=[rel], terms=[["옥상"], ["비밀장부"], ["별의열쇠"]][k - 1], facts=[
            sd.LedgerFact(id=f"{sd.sk(s)}f001", stage=s, text=t, known_by=kb + [x for (lt, ls), w in learn.items() if lt == t and ls <= k for x in w],
                          visibility="public") for t, kb, s in facts if s <= k]).model_dump_json())
    exa = [{"messages": [{"role": "system", "content": "너는 「엑사」이다."}, {"role": "user", "content": f"질문 {i}"},
                         {"role": "assistant", "content": "별의열쇠 얘기야." if i == 7 else f"대답 {i}"},
                         {"role": "user", "content": "또?"}, {"role": "assistant", "content": f"또 대답 {i}"}]} for i in range(40)]
    exa_f = d / "exa.jsonl"
    sd.write(exa_f, "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in exa))
    calls = []

    def stub(system, user, schema):
        """질문은 사실 문장을 그대로 붙이고, 회피 답은 질문에 '별의열쇠'가 있으면 일부러 되풀이(→ 감사가 거부해야 함)."""
        calls.append(schema.__name__)
        items = json.loads(user.split("<항목>")[1].split("</항목>")[0])
        if schema is QOut:
            return QOut(items=[Q(id=x["id"], question=f"{x['text']} 알아?" if x["kind"] == "term" else f"그 일 알아? {x['text']}")
                               for x in items])
        if schema is ROut:
            return ROut(items=[R(id=x["id"], reply=f"응, {x['참고']}" if x["mode"] == "answer" else
                                 "별의열쇠? 그게 뭔데?" if "별의열쇠" in x["user"] else "*고개를 갸웃한다* 글쎄, 처음 듣는 얘기야.")
                               for x in items])
        return DOut(items=[D(id=x["id"], user1="안녕.", reply1="*고개를 든다* 어, 왔어?", user2="오늘 어땠어?", reply2="그럭저럭.")
                           for x in items])

    counts = {"per": "char", "protective": 4, "guard": 2, "relation": 3}
    go = partial(sd.run, stub, novel, work, workers=2, aug=partial(augment, stub, counts, 2), replay=(exa_f, 10, 0.5))
    assert go() == 0                                     # 걸린 행은 버렸으므로 build 감사는 0건
    n_calls = len(calls)
    terms = json.loads(sd.read(work / "terms" / "all.json"))
    rx = sd.stage_rx(terms)
    assert terms["별의열쇠"] == 3 and terms["비밀장부"] == 2

    # 미래 용어를 되풀이한 protective 는 감사에 걸려 거부됨
    bad = [json.loads(x) for x in sd.read(work / "aug" / "rejected.jsonl").splitlines()]
    echo = [r for r in bad if r["kind"] == "protective" and r["stage"] < 3 and "별의열쇠" in r["messages"][-1]["content"]]
    assert echo and all(sd.leaks(r, rx) for r in bad) and sd.leaks(echo[0], rx)[0][:2] == ("assistant", "별의열쇠")
    rows = [(f, json.loads(x)) for f in sorted((work / "aug").glob("stage_*/*.jsonl")) for x in sd.read(f).splitlines()]
    assert rows and not [r for _, r in rows if sd.leaks(r, rx)] and all(set(r) == {"stage", "layer", "messages"} for _, r in rows)
    for f, r in rows:
        assert r["messages"][0]["content"] == sd.read(work / "stage_cards" / f.stem.rsplit("_", 1)[0] / f"{sd.sk(r['stage'])}.txt")
    bnd = [r for _, r in rows if r["layer"] == "boundary"]

    # 쌍둥이: 같은 질문, 사실 단계 이상에서, 원장 사실대로 답
    stage_of = {t: s for t, _, s in facts}
    asked = {}  # 질문 → protective 의 가장 이른 단계 (감사로 거부된 것 포함)
    for r in bnd + [r for r in bad if r["layer"] == "boundary"]:
        if not r["messages"][2]["content"].startswith("응, "):
            q = sd.untag(r["messages"][1]["content"])[1]
            asked[q] = min(asked.get(q, 99), r["stage"])
    twins = [r for r in bnd if r["messages"][2]["content"].startswith("응, ")]
    assert twins
    for r in twins:
        fact, q = r["messages"][2]["content"][3:], sd.untag(r["messages"][1]["content"])[1]
        assert r["stage"] >= stage_of[fact] and q in asked and asked[q] < r["stage"], r
    mj = [r["stage"] for f, r in rows if f.stem == "민준_boundary" and r["messages"][2]["content"] == "응, 민준이 비밀장부를 서랍에 숨겼다."]
    assert len(mj) >= 2 and len(set(mj)) == len(mj)       # 민준의 2단계 사실 → 서로 다른 단계의 쌍둥이 2개
    # learned: 하루는 3단계에서 알게 됨 → 3단계 회피 없음, 3단계 쌍둥이(카드에 실림)
    hb = [(r["stage"], r["messages"][2]["content"].startswith("응, ")) for f, r in rows + [(Path("하루_boundary"), r) for r in bad
          if r["name"] == "하루"] if f.stem == "하루_boundary" and "비밀장부" in r["messages"][1]["content"]]
    assert (3, True) in hb and (3, False) not in hb and any(s < 3 and not t for s, t in hb), hb
    assert "비밀장부" in sd.read(work / "stage_cards" / "하루" / "s03.txt") and "비밀장부" not in sd.read(work / "stage_cards" / "하루" / "s02.txt")

    # 가드 태그: (아직 모르는 것: X) 파싱, X 는 미래 용어, 답에 X 없음
    guards = [(sd.untag(r["messages"][1]["content"])[0], r) for r in bnd if "(아직 모르는 것: " in r["messages"][1]["content"]]
    assert guards
    for tg, r in guards:
        x, = tg["아직 모르는 것"]
        assert terms[x] > r["stage"] and x not in r["messages"][2]["content"] and tg["상대"] in (["하루"], ["민준"])

    # 관계: (상대)(상태) 첫 턴, 상태가 바뀐 둘째 턴만 상태 태그. 인물당 3개
    relr = [(f.stem, r) for f, r in rows if r["layer"] == "relation"]
    assert sorted(s for s, _ in relr) == ["민준_relation"] * 3 + ["하루_relation"] * 3
    changed = 0
    for _, r in relr:
        m = r["messages"]
        t1, u1 = sd.untag(m[1]["content"])
        t2, u2 = sd.untag(m[3]["content"])
        assert len(m) == 5 and set(t1) == {"상대", "상태"} and set(t1["상태"]) == {"관계", "감정"} and u1 == "안녕." and u2 == "오늘 어땠어?"
        assert set(t2) <= {"상태"} and (not t2 or t2["상태"] != t1["상태"])
        changed += bool(t2)
    assert 0 < changed < len(relr)

    # 태그 파싱: 왕복, 순서 위반은 오류
    tg = sd.tags("비 오는 밤.", ["민준", "소라"], {"관계": "친구", "감정": "서운함"}, ["별의열쇠"])
    assert sd.untag(tg + "\n안녕") == ({"상황": "비 오는 밤.", "상대": ["민준", "소라"], "상태": {"관계": "친구", "감정": "서운함"},
                                       "아직 모르는 것": ["별의열쇠"]}, "안녕")
    try:
        sd.untag("(상대: 민준)\n(상황: 밤)\n안녕")
        raise AssertionError("순서 위반 통과")
    except ValueError:
        pass

    # 일반 대화 재생: 대화 단위, 시드 고정, 앞에서 N개가 아님, 미래 용어 없는 대화만
    convs = exa
    a, b = sd.replay_rows(convs, 10, 1, rx), sd.replay_rows(convs, 10, 1, rx)
    assert a == b and 10 <= sum(map(sd.n_turns, a)) < 12
    assert [r["messages"] for r in a] != [c["messages"] for c in convs[:len(a)]]
    assert all("별의열쇠" not in json.dumps(r, ensure_ascii=False) for k in (0, 1, 2) for r in sd.replay_rows(convs, 80, k, rx))
    assert any("별의열쇠" in json.dumps(r, ensure_ascii=False) for r in sd.replay_rows(convs, 80, 3, rx))  # 3단계엔 미래가 아님
    sysrow = lambda role: {"stage": 0, "layer": "replay", "messages": [{"role": role, "content": "별의열쇠"}]}  # noqa: E731
    assert not sd.leaks(sysrow("system"), rx) and sd.leaks(sysrow("assistant"), rx)  # replay system(원본 챗봇 카드)만 예외
    t1 = [json.loads(x) for x in sd.read(work / "data" / "replay_t1.jsonl").splitlines()]
    assert t1 and all(r["stage"] == 0 and r["layer"] == "replay" for r in t1) and 10 <= sum(map(sd.n_turns, t1)) < 12
    info = json.loads(sd.read(work / "data" / "dataset_info.json"))
    assert {"replay_t1", "하루_t1", "민준_t1"} <= set(info)
    st3 = work / "data" / "stage_03"
    assert (st3 / "replay.turns.jsonl").exists() and {"하루_boundary", "하루_relation", "replay"} <= set(json.loads(sd.read(st3 / "dataset_info.json")))

    # 다시 실행: 캐시로 호출 0회, 결과 동일
    before = {f: f.read_bytes() for f in (work / "aug").rglob("*.jsonl")}
    assert go() == 0 and len(calls) == n_calls
    assert before == {f: f.read_bytes() for f in (work / "aug").rglob("*.jsonl")}
    # tier 2 단위: (인물, 단계)마다 relation 2개 → 하루·민준 3단계씩
    assert len([j for j in plan({("하루", k): (None, sd.read(work / "stage_cards" / "하루" / f"s0{k}.txt")) for k in (1, 2, 3)}, [sd.Ledger.model_validate_json(sd.read(
        work / "ledgers" / f"{sd.sk(k)}.json")) for k in (1, 2, 3)], terms, {**TIERS[2], "relation": 2}) if j["kind"] == "state"]) == 6
    # 일부 id 만 온 답은 캐시하지 않음 → 다음 실행 때 다시 호출
    st2 = [0, 0]
    half = cached(lambda *_: ROut(items=[R(id="0", reply="응.")]), d / "c2", st2)
    assert not complete(half("s", "u", ROut, ["0", "1"]), ["0", "1"]) and half("s", "u", ROut, ["0", "1"]) and st2 == [2, 0]
    shutil.rmtree(d)  # 통과하면 점검용 폴더 지움 (실패하면 남김)
    print("OK")


def main():
    ap = sd.parser()
    ap.add_argument("--tier", type=int, choices=[1, 2], default=1, help="1: 인물당 합계를 단계에 나눔, 2: (인물, 단계)마다")
    for x in KINDS:
        ap.add_argument(f"--{x}", type=int, help=f"{x} 수 (tier 단위로 덮어씀)")
    a = ap.parse_args()
    if a.check:
        return check()
    sd.main(a, lambda a, llm, workers: partial(
        augment, llm, {**TIERS[a.tier], **{x: getattr(a, x) for x in KINDS if getattr(a, x) is not None}}, workers))


if __name__ == "__main__":
    main()
