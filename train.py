"""Kanana-2-3B-instruct QLoRA SFT (캐릭터 챗봇용).

설치:  pip install -U torch transformers peft trl bitsandbytes datasets accelerate
데이터: data.jsonl, 한 줄 = 대화 하나
  {"messages":[{"role":"system","content":"너는 '하루'. 츤데레 고양이 수인..."},
               {"role":"user","content":"안녕"},
               {"role":"assistant","content":"흥, 왜 이제 와."}, ...]}

  python train.py --check                      # GPU 없이 데이터/마스크 점검
  python train.py --data data.jsonl --out out  # 학습 → out/ 에 LoRA 어댑터
  python train.py --merge out --out merged     # 어댑터 병합 → merged/ (GGUF 변환용)
"""
import argparse

from paths import BASE_MODEL  # 캐시·임시 파일을 프로젝트 안으로 (transformers 보다 먼저)
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = str(BASE_MODEL)  # kakaocorp/kanana-2-3b-instruct 를 프로젝트 안(models/)에 둔 것


def explode(batch):
    # Kanana 템플릿은 '마지막 user 이후' assistant 턴에만 {% generation %}(=loss)을 건다.
    # 대화를 assistant 턴마다 잘라 샘플로 펼쳐야 모든 턴이 학습된다.
    # ponytail: 턴 수 n이면 토큰 O(n²). 대화가 길면 앞부분을 잘라 히스토리 상한을 두면 됨.
    return {"messages": [msgs[: i + 1] for msgs in batch["messages"]
                         for i, m in enumerate(msgs) if m["role"] == "assistant"]}


def load_data(path, tok, max_len):
    from datasets import load_dataset
    ds = load_dataset("json", data_files=path, split="train")
    ds = ds.map(explode, batched=True, remove_columns=ds.column_names)
    # max_len 초과 샘플은 뒤(정답 턴)가 잘려 loss가 0이 되므로 버린다.
    n = len(ds)
    # return_dict=False: transformers 5.x 기본값(dict)이면 len() 이 키 개수(2)라 아무것도 안 걸러짐
    ds = ds.filter(lambda x: len(tok.apply_chat_template(x["messages"], tokenize=True, return_dict=False)) <= max_len)
    print(f"samples: {len(ds)} (dropped {n - len(ds)} > {max_len} tokens)")
    return ds


def check():
    tok = AutoTokenizer.from_pretrained(MODEL)
    conv = [{"role": "system", "content": "너는 하루."},
            {"role": "user", "content": "안녕"}, {"role": "assistant", "content": "흥, 왜 이제 와."},
            {"role": "user", "content": "미안"}, {"role": "assistant", "content": "...용서해 줄게."}]
    samples = explode({"messages": [conv]})["messages"]
    assert len(samples) == 2, samples
    for s in samples:
        out = tok.apply_chat_template(s, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
        target = tok.decode([t for t, m in zip(out["input_ids"], out["assistant_masks"]) if m])
        assert s[-1]["content"] in target, f"loss 구간에 정답 없음: {target!r}"
        assert "안녕" not in target and "미안" not in target, f"user 턴이 loss에 섞임: {target!r}"
        print("loss 구간:", repr(target))
    print("OK")


def train(a):
    import torch
    from peft import LoraConfig
    from transformers import BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        torch_dtype=torch.bfloat16,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=load_data(a.data, tok, a.max_len),
        peft_config=LoraConfig(
            r=a.r, lora_alpha=a.r * 2, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        args=SFTConfig(
            output_dir=a.out,
            assistant_only_loss=True,          # 템플릿의 {% generation %} 구간만 학습
            max_length=a.max_len,
            per_device_train_batch_size=a.bs,
            gradient_accumulation_steps=16 // a.bs,
            num_train_epochs=a.epochs,
            learning_rate=a.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)


def merge(a):
    import torch
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    PeftModel.from_pretrained(base, a.merge).merge_and_unload().save_pretrained(a.out)
    AutoTokenizer.from_pretrained(MODEL).save_pretrained(a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--merge", metavar="ADAPTER_DIR")
    p.add_argument("--data", default="data.jsonl")
    p.add_argument("--out", default="out")
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--r", type=int, default=32)
    p.add_argument("--bs", type=int, default=2, help="8GB VRAM이면 1")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    a = p.parse_args()
    check() if a.check else merge(a) if a.merge else train(a)
