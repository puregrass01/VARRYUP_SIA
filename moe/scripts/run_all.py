"""OCR·카드가 준비된 픽시부터 순서대로 버전별 LoRA 를 학습한다 (데이터 → QLoRA → q8_0 GGUF). 저장소 루트에서 실행.

  python moe/scripts/run_all.py --dry-run          # 무엇을 할지(또는 왜 건너뛰는지)만 출력
  python moe/scripts/run_all.py [--pixie 레아스]    # 실행. 이미 만든 어댑터는 건너뜀 → 중단돼도 다시 실행하면 이어서
  python moe/scripts/run_all.py --check

대상: dataset/pixie_roster.tsv 의 상태 "OCR 있음" + cards/<픽시>.txt 에 TODO 없음. 순서: model_id 배정 픽시 → 나머지(로스터 순).
버전: versions/version_boundaries.tsv 의 행 순서(v1→v4). 버전마다 그 버전까지의 누적 데이터로 베이스에서 따로 학습하고,
서빙 때도 버전 어댑터 1개만 켠다(어댑터 합산 없음). v4 는 story_ch_max(픽시별 메인 챕터)가 정해져야 실행.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

MOE = Path(__file__).resolve().parent.parent
ROOT = MOE.parent
CONVERT = ROOT / "tools" / "llama.cpp-src" / "convert_lora_to_gguf.py"


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def card_ready(pixie):
    p = MOE / "cards" / f"{pixie}.txt"
    return p.exists() and "TODO" not in p.read_text(encoding="utf-8")


def plan(roster, versions, ready, done):
    """→ [(픽시, 버전, 'run' | 건너뛴 이유)]"""
    order = sorted((r for r in roster if r["상태"] == "OCR 있음"), key=lambda r: (not r["model_id"], int(r["model_id"] or 0), roster.index(r)))
    out = []
    for r in order:
        pix = r["픽시"]
        for v in (x for x in versions if x["픽시"] == pix):
            if not ready(pix):
                why = "카드 TODO 남음"
            elif done(pix, v["버전"]):
                why = "이미 있음"
            elif v["버전"] == "v4" and not v["story_ch_max"].strip():
                why = "v4 메인 챕터 미정"
            else:
                why = "run"
            out.append((pix, v["버전"], why))
    return out


def adapter_dir(pix, ver):
    return ROOT / "saves" / "kanana-2-3b" / "lora" / f"{pix}_{ver}"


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
                card_ready, lambda p, v: (adapter_dir(p, v) / "adapter_model.safetensors").exists())
    for pix, ver, why in todo:
        if a.pixie and pix != a.pixie:
            continue
        print(f"== {pix} {ver}: {why}", flush=True)
        if why != "run":
            continue
        name, out = f"{pix}_{ver}", adapter_dir(pix, ver)
        run([py, MOE / "scripts" / "tsv_to_turns.py", "--pixie", pix, "--version", ver, "--out", "data"], a.dry_run)
        run([py, "lf.py", "train", "lf_kanana_qlora.yaml", "dataset_dir=data", f"dataset={name}",
             f"output_dir={out.relative_to(ROOT).as_posix()}"], a.dry_run)
        gguf = ROOT / "saves" / "lora-gguf" / f"{name}-r32-q8_0.gguf"
        gguf.parent.mkdir(parents=True, exist_ok=True)
        run([py, CONVERT, "--base", ROOT / "models" / "kanana-2-3b-instruct", "--outtype", "q8_0",
             "--outfile", gguf, out], a.dry_run)


def check():
    roster = [{"픽시": "B", "model_id": "", "상태": "OCR 있음"}, {"픽시": "A", "model_id": "101", "상태": "OCR 있음"},
              {"픽시": "C", "model_id": "", "상태": "OCR 대기"}]
    vs = [{"픽시": p, "버전": v, "story_ch_max": ""} for p in "ABC" for v in ("v1", "v2", "v4")]
    got = plan(roster, vs, lambda p: p != "B", lambda p, v: (p, v) == ("A", "v1"))
    assert got == [("A", "v1", "이미 있음"), ("A", "v2", "run"), ("A", "v4", "v4 메인 챕터 미정"),
                   ("B", "v1", "카드 TODO 남음"), ("B", "v2", "카드 TODO 남음"), ("B", "v4", "카드 TODO 남음")], got
    print("OK")


if __name__ == "__main__":
    main()
