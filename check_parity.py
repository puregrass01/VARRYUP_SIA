"""학습 전 점검: 단계 데이터 turns 샘플이 LlamaFactory(qwen3, enable_thinking=false, mask_history=true)와 Kanana 공식 템플릿에서 토큰까지 같은지.
  HF_HUB_OFFLINE=1 python -X utf8 check_parity.py work/<책>/data"""
import json, random, sys
from pathlib import Path
from paths import BASE_MODEL  # 캐시를 프로젝트 안으로 정하므로 transformers 보다 먼저
from transformers import AutoTokenizer
from llamafactory.hparams import DataArguments
from llamafactory.data.template import get_template_and_fix_tokenizer

data = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
tpl = get_template_and_fix_tokenizer(tok, DataArguments(template="qwen3", enable_thinking=False))

rows = [json.loads(l) for f in sorted(data.glob("stage_*/*.turns.jsonl")) for l in f.read_text(encoding="utf-8").splitlines()]
random.Random(0).shuffle(rows)
by_layer = {}
for r in rows:  # 층마다 고르게, 여러 턴짜리 우선
    by_layer.setdefault(r.get("layer"), []).append(r)
pick = [r for L in by_layer.values() for r in sorted(L, key=lambda r: -len(r["messages"]))[:2]]
ok = 0
for r in pick:
    m = r["messages"]
    sys_msg, conv = m[0]["content"], m[1:]
    pairs = tpl.encode_multiturn(tok, conv, sys_msg, None, True)  # 학습 경로와 같게: mask_history=true → discarding_history_cot
    lf = [t for s, t2 in pairs for t in s + t2]
    hf = tok.apply_chat_template(m, tokenize=True, enable_thinking=False)
    hf = hf["input_ids"] if isinstance(hf, dict) or hasattr(hf, "keys") else hf
    same = lf == hf or lf == hf[:len(lf)] and tok.decode(hf[len(lf):]).strip() == ""
    ok += same
    print(f"layer={r.get('layer')} stage={r.get('stage')} turns={len(conv)} lf={len(lf)} hf={len(hf)} {'OK' if same else 'DIFF'}")
    if not same:
        k = next((i for i, (a, b) in enumerate(zip(lf, hf)) if a != b), min(len(lf), len(hf)))
        print("  LF:", repr(tok.decode(lf[max(0, k - 20):k + 20])))
        print("  HF:", repr(tok.decode(hf[max(0, k - 20):k + 20])))
print(f"{ok}/{len(pick)} token-identical")
