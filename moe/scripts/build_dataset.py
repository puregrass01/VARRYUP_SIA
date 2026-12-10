"""유튜브 픽시 에피소드 OCR 결과 → moe/dataset/ (에피소드별 대본 TSV + 목록 + 로스터 + 카드·버전표 골격).

  python moe/scripts/build_dataset.py --src <scenario_ocr/out 폴더> [--nick 닉네임 ...] [--forbid 문자열 ...]
  python moe/scripts/build_dataset.py --check

입력(--src): 영상마다 <영상ID>.tsv (열: 시각·화자·일러스트·본문) + <영상ID>.episodes.tsv
  (열: 번호·시작·끝·종류·제목·픽시·상태·줄). 상태 ok/manual 만 사용, 같은 번호는 뒤 행(manual)이 앞 행을 덮되
  비어 있는 종류·제목은 앞 행 값을 물려받는다.
--nick   본문에 나온 플레이어 닉네임 → *player* 로 바꿈(여러 개 가능). 저장소에 닉네임을 적지 않으려고 인자로만 받는다.
--forbid 출력에 남으면 안 되는 문자열(업로더 이름 등). 하나라도 남으면 종료 코드 1.
이미 있는 cards/<픽시>.txt 와 versions/version_boundaries.tsv 행은 덮어쓰지 않는다(직접 작성한 내용 보존).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

MOE = Path(__file__).resolve().parent.parent
DATASET = MOE / "dataset"
HEAD = ["시각", "화자", "일러스트", "본문"]

# 원본번호(트로브 폴더) ↔ 픽시 35기. model_id 는 게임에 배정된 5기만
ROSTER = ("라헬10002 카나10003 에밀리10004 아이린10005 퓨리스10006 율리아10007 안나10008 라일라10009 카루10010 "
          "로시난테10011 마요10012 루시10013 라비10014 에리얼10015 큐비10016 데비10017 아키10018 네이즈10019 "
          "라시스10020 리타10021 에레스10022 로디10023 메이디10024 플로렌스10025 오필리아10026 아미10027 "
          "에이프릴10028 캐시10029 이누에10030 지니10031 레아스10032 마들렌10050 크루아10051 브리10052 노엘10053").split()
MODEL_ID = {"레아스": 101, "에밀리": 102, "퓨리스": 103, "지니": 104, "라비": 105}
# 자동 판별이 틀린 에피소드의 픽시 (영상ID, 번호) → 픽시. 근거: 대본 화자 집계
FIX_PIXIE = {("NcRr_5CPeIY", "9"): "지니"}  # '루시'로 판별됐으나 화자는 지니 37줄·루시 0줄
# 학습에 넣는 에피소드 번호. 히든 5~8 은 일반 1~4 의 재방송(같은 대본)이라 제외
KEEP = {"1", "2", "3", "4", "9"}
# 버전 경계 (사용자 결정 2026-12-10): 버전 → 게임 조건, 학습에 넣을 에피소드(누적). v4 장 상한은 픽시마다 다름(빈칸=미정)
VERSIONS = (("v1", "기본 (ep1~4 전부 클리어 전)", "1"),
            ("v2", "ep1~4 전부 클리어", "1,2,3,4"),
            ("v3", "ep9(히든) 클리어", "1,2,3,4,9"),
            ("v4", "픽시별 메인 챕터 클리어", "1,2,3,4,9"))


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write(p, header, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def secs(t):
    s = 0.0
    for part in t.split(":"):
        s = s * 60 + float(part)
    return s


def episodes_of(rows):
    """에피소드 목록 행 → {번호: 행}. ok/manual 만, 뒤 행 우선, 빈 칸은 같은 번호 앞 행에서 물려받음."""
    seen, out = {}, {}
    for e in rows:
        n = e["번호"]
        prev = seen.get(n, {})
        merged = {k: (v if v not in ("", "None") else prev.get(k, "")) for k, v in e.items()}
        seen[n] = merged
        if e["상태"] in ("ok", "manual") and n in KEEP:
            out[n] = merged
    return out


def cut(lines, ep, nicks):
    a, b = float(ep["시작"]), float(ep["끝"])
    seg = []
    for l in lines:
        if l["시각"] != "시각" and a <= secs(l["시각"]) < b:  # 원본에 섞인 머리행 제외
            text = l["본문"]
            for n in nicks:
                text = text.replace(n, "*player*")
            seg.append([l["시각"], l["화자"], l["일러스트"], text])
    return seg


def build(src, nicks, forbid):
    index = []
    for ep_file in sorted(src.glob("*.episodes.tsv")):
        vid = ep_file.name[: -len(".episodes.tsv")]
        lines = read(src / f"{vid}.tsv")
        for n, e in sorted(episodes_of(read(ep_file)).items(), key=lambda x: int(x[0])):
            seg = cut(lines, e, nicks)
            pix = FIX_PIXIE.get((vid, n), e["픽시"])
            write(DATASET / "episodes" / pix / f"ep_{int(n):02d}.tsv", HEAD, seg)
            index.append([pix, int(n), e["종류"] or "NORMAL", e["제목"], vid, e["시작"], e["끝"], len(seg)])
    index.sort()
    write(DATASET / "episodes_index.tsv", ["픽시", "번호", "종류", "제목", "영상", "시작", "끝", "줄"], index)

    roster = []
    for tok in ROSTER:
        name, num = re.match(r"(\D+)(\d+)", tok).groups()
        eps = [r for r in index if r[0] == name]
        lines = sum(1 for r in eps for l in read(DATASET / "episodes" / name / f"ep_{r[1]:02d}.tsv") if l["화자"] == name)
        roster.append([name, num, MODEL_ID.get(name, ""), ",".join(str(r[1]) for r in eps) or "-", lines,
                       "OCR 있음" if eps else "OCR 대기"])
    write(DATASET / "pixie_roster.tsv", ["픽시", "원본번호", "model_id", "에피소드", "본인 대사 줄", "상태"], roster)

    tpl = (MOE / "cards" / "_TEMPLATE.txt").read_text(encoding="utf-8")
    for r in roster:
        card = MOE / "cards" / f"{r[0]}.txt"
        if not card.exists():
            card.write_text(tpl.replace("{이름}", r[0]), encoding="utf-8")

    vb_path = MOE / "versions" / "version_boundaries.tsv"
    vb = read(vb_path) if vb_path.exists() else []
    have = {(r["픽시"], r["버전"]) for r in vb}
    rows = [[r["픽시"], r["버전"], r["조건"], r["episodes"], r["story_ch_max"]] for r in vb]
    rows += [[r[0], v, cond, eps, ""] for r in roster for v, cond, eps in VERSIONS if (r[0], v) not in have]
    write(vb_path, ["픽시", "버전", "조건", "episodes", "story_ch_max"], rows)

    leaks = [str(p) for p in DATASET.rglob("*.tsv") for s in forbid if s and s in p.read_text(encoding="utf-8")]
    for r in index:
        print("\t".join(map(str, r)))
    print(f"episodes {len(index)}, pixies {len({r[0] for r in index})}, forbidden-string hits {len(leaks)}")
    if leaks:
        print("\n".join(leaks), file=sys.stderr)
        sys.exit(1)


def check():
    rows = [{"번호": "4", "시작": "813", "끝": "2269", "종류": "", "제목": "해답풀이", "픽시": "퓨리스", "상태": "no_clear", "줄": "1"},
            {"번호": "9", "시작": "None", "끝": "99", "종류": "HIDDEN", "제목": "(히든) 모자", "픽시": "라비", "상태": "no_title", "줄": "0"},
            {"번호": "4", "시작": "813", "끝": "1127", "종류": "", "제목": "", "픽시": "퓨리스", "상태": "manual", "줄": "1"},
            {"번호": "9", "시작": "50", "끝": "99", "종류": "", "제목": "", "픽시": "라비", "상태": "manual", "줄": "1"}]
    e = episodes_of(rows)
    assert e["4"]["끝"] == "1127" and e["4"]["제목"] == "해답풀이", e["4"]
    assert "5" not in episodes_of([dict(rows[0], 번호="5", 상태="ok")])
    assert e["9"]["시작"] == "50" and e["9"]["종류"] == "HIDDEN" and e["9"]["제목"] == "(히든) 모자", e["9"]
    lines = [{"시각": "00:49.0", "화자": "", "일러스트": "", "본문": "x"},
             {"시각": "01:00.0", "화자": "Player", "일러스트": "", "본문": "난 홍길동이야"},
             {"시각": "01:39.0", "화자": "라비", "일러스트": "", "본문": "y"}]
    assert cut(lines, {"시작": "50", "끝": "99"}, ["홍길동"]) == [["01:00.0", "Player", "", "난 *player*이야"]]
    assert secs("1:02:03.5") == 3723.5
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path)
    ap.add_argument("--nick", action="append", default=[])
    ap.add_argument("--forbid", action="append", default=[])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check or not a.src:
        check()
    else:
        build(a.src, a.nick, a.forbid)
