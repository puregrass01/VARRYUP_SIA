"""OCR·카드가 준비된 픽시부터 순서대로 버전별 LoRA 를 학습한다 (데이터 → QLoRA → q8_0 GGUF). 저장소 루트에서 실행.

  python moe/scripts/run_all.py --dry-run          # 무엇을 할지(또는 왜 건너뛰는지)만 출력
  python moe/scripts/run_all.py [--pixie 레아스]    # 실행. GGUF 와 데이터 지문(.sha256)이 맞는 버전은 건너뜀
                                                   # → 중단돼도 다시 실행하면 이어서, 카드·별칭·대본이 바뀐 버전은 다시 학습
  python moe/scripts/run_all.py --check

대상: dataset/pixie_roster.tsv 의 상태 "OCR 있음" + cards/<픽시>.txt 에 TODO 없음 + dataset/protect/<픽시>.tsv 있음. 순서: model_id 배정 픽시 → 나머지(로스터 순).
버전: versions/version_boundaries.tsv 의 행 순서(v1→v4). 버전마다 그 버전까지의 누적 데이터로 베이스에서 따로 학습하고,
서빙 때 기본은 버전 어댑터 1개만 켠다(합산은 경우에 따라, README §0-4). v4 는 story_ch_max(픽시별 메인 챕터)가 정해져야 실행.
"""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tsv_to_turns import build

MOE = Path(__file__).resolve().parent.parent
ROOT = MOE.parent
CONVERT = ROOT / "tools" / "llama.cpp-src" / "convert_lora_to_gguf.py"


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def card_ready(pixie):
    """카드 TODO 0개 + 보호 장면 파일(dataset/protect/<픽시>.tsv) 있음."""
    p = MOE / "cards" / f"{pixie}.txt"
    return p.exists() and "TODO" not in p.read_text(encoding="utf-8") and (MOE / "dataset" / "protect" / f"{pixie}.tsv").exists()


def plan(roster, versions, ready, done):
    """→ [(픽시, 버전, 'run' | 건너뛴 이유)]"""
    order = sorted((r for r in roster if r["상태"] == "OCR 있음"), key=lambda r: (not r["model_id"], int(r["model_id"] or 0), roster.index(r)))
    out = []
    for r in order:
        pix = r["픽시"]
        for v in (x for x in versions if x["픽시"] == pix):
            if not ready(pix):
                why = "카드 TODO 또는 보호 샘플 없음"
            elif v["버전"] == "v4" and not v["story_ch_max"].strip():  # done() 보다 먼저: 지문 계산이 미정 v4 에서 멈춤
                why = "v4 메인 챕터 미정"
            elif done(pix, v["버전"]):
                why = "이미 있음"
            else:
                why = "run"
            out.append((pix, v["버전"], why))
    return out


def adapter_dir(pix, ver):
    return ROOT / "saves" / "kanana-2-3b" / "lora" / f"{pix}_{ver}"


def gguf_path(pix, ver):
    return ROOT / "saves" / "lora-gguf" / f"{pix}_{ver}-r32-q8_0.gguf"


def digest(pix, ver):
    """학습 데이터 지문: 카드·별칭·대본·변환 규칙 중 하나라도 바뀌면 달라짐."""
    rows = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in build(pix, ver)[0])
    return hashlib.sha256(rows.encode("utf-8")).hexdigest()


def done(gguf, dig):
    """끝난 버전 = 마지막 산출물(GGUF)이 있고 그 옆 지문이 지금 데이터와 같음. 지문은 GGUF 뒤에 쓰므로 중간에 죽으면 다시 함."""
    stamp = gguf.with_suffix(".sha256")
    return gguf.exists() and stamp.exists() and stamp.read_text(encoding="utf-8") == dig


def run(cmd, dry):
    print(">", " ".join(map(str, cmd)), flush=True)
    if not dry:
        subprocess.run(list(map(str, cmd)), cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pixie")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    py = sys.executable
    todo = plan(read(MOE / "dataset" / "pixie_roster.tsv"), read(MOE / "versions" / "version_boundaries.tsv"),
                card_ready, lambda p, v: done(gguf_path(p, v), digest(p, v)))
    for pix, ver, why in todo:
        if a.pixie and pix != a.pixie:
            continue
        print(f"== {pix} {ver}: {why}", flush=True)
        if why != "run":
            continue
        name, out, gguf, dig = f"{pix}_{ver}", adapter_dir(pix, ver), gguf_path(pix, ver), digest(pix, ver)
        run([py, MOE / "scripts" / "tsv_to_turns.py", "--pixie", pix, "--version", ver, "--out", "data"], a.dry_run)
        if out.exists() and not a.dry_run:
            shutil.rmtree(out)  # 옛 checkpoint-* 가 남아 있으면 LlamaFactory 가 거기서 이어서 0스텝만 학습함
        run([py, "lf.py", "train", "lf_kanana_qlora.yaml", "dataset_dir=data", f"dataset={name}",
             f"output_dir={out.relative_to(ROOT).as_posix()}"], a.dry_run)
        gguf.parent.mkdir(parents=True, exist_ok=True)
        run([py, CONVERT, "--base", ROOT / "models" / "kanana-2-3b-instruct", "--outtype", "q8_0",
             "--outfile", gguf, out], a.dry_run)
        if not a.dry_run:
            for c in out.glob("checkpoint-*"):
                shutil.rmtree(c)  # 버전마다 ~0.65GB(옵티마이저 상태). 서빙·변환엔 루트 어댑터만 씀
            gguf.with_suffix(".sha256").write_text(dig, encoding="utf-8")


def check():
    roster = [{"픽시": "B", "model_id": "", "상태": "OCR 있음"}, {"픽시": "A", "model_id": "101", "상태": "OCR 있음"},
              {"픽시": "C", "model_id": "", "상태": "OCR 대기"}]
    vs = [{"픽시": p, "버전": v, "story_ch_max": ""} for p in "ABC" for v in ("v1", "v2", "v4")]
    got = plan(roster, vs, lambda p: p != "B", lambda p, v: (p, v) == ("A", "v1"))
    assert got == [("A", "v1", "이미 있음"), ("A", "v2", "run"), ("A", "v4", "v4 메인 챕터 미정"),
                   ("B", "v1", "카드 TODO 또는 보호 샘플 없음"), ("B", "v2", "카드 TODO 또는 보호 샘플 없음"),
                   ("B", "v4", "카드 TODO 또는 보호 샘플 없음")], got
    with tempfile.TemporaryDirectory() as d:
        g = Path(d) / "A_v1-r32-q8_0.gguf"
        assert not done(g, "h")
        g.write_bytes(b"")
        assert not done(g, "h")  # GGUF 만 있음 = 변환 직후 죽음 → 다시
        g.with_suffix(".sha256").write_text("old", encoding="utf-8")
        assert not done(g, "h")  # 카드·데이터가 바뀜 → 다시
        g.with_suffix(".sha256").write_text("h", encoding="utf-8")
        assert done(g, "h")
    print("OK")


if __name__ == "__main__":
    main()
