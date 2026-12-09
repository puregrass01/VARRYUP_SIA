#!/bin/bash
# P0b 학습 실험: (1) bf16 쌓기(exa 병합 + 새 r8) VRAM·처리량 (2) 같은 설정 QLoRA 대조 (3) QLoRA 중단 후 자동 이어하기
OUT="$(realpath -m "${1:?결과 폴더, 예: bench/results/<날짜>/train}")"; mkdir -p "$OUT"
cd "$(dirname "$0")/.."   # kanana-qlora
export HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
LF=".venv-lf/Scripts/python.exe lf.py"   # 캐시·임시 파일을 프로젝트 안에 두는 실행기
rm -rf work/spike

sampler() { while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$1"; sleep 0.5; done; }
peak() { sort -n "$1" | tail -1; }
COMMON="dataset_dir=data dataset=exa per_device_train_batch_size=2 gradient_accumulation_steps=1 save_steps=100000 logging_steps=10 include_effective_tokens_per_second=true plot_loss=false lora_rank=8 lora_alpha=16"

run() {
  tag=$1; shift
  : > "$OUT/vram-$tag.txt"; sampler "$OUT/vram-$tag.txt" & S=$!
  t0=$(date +%s); $LF train lf_kanana_qlora.yaml "$@" > "$OUT/train-$tag.log" 2>&1; rc=$?; t1=$(date +%s)
  kill $S; echo "$tag rc=$rc wall=$((t1-t0))s peak_vram_mib=$(peak "$OUT/vram-$tag.txt") idle_mib=$(head -1 "$OUT/vram-$tag.txt")"
  grep -E "effective_tokens_per_sec|train_runtime|train_samples_per_second|Merged|Error|error" "$OUT/train-$tag.log" | tail -6
}

run bf16stack quantization_bit=null adapter_name_or_path=saves/kanana-2-3b/lora/exa create_new_adapter=true \
    output_dir=work/spike/bf16stack max_steps=40 $COMMON
run qlora_r8 output_dir=work/spike/qlora_r8 max_steps=40 $COMMON

# 이어하기: checkpoint-10 이 생기면 강제 종료 후 같은 명령 재실행
RES="output_dir=work/spike/resume max_steps=30 save_steps=10 dataset_dir=data dataset=exa per_device_train_batch_size=1 gradient_accumulation_steps=1 logging_steps=5 plot_loss=false lora_rank=8 lora_alpha=16"
$LF train lf_kanana_qlora.yaml $RES > "$OUT/train-resume1.log" 2>&1 & P=$!
for i in $(seq 1 600); do [ -d work/spike/resume/checkpoint-10 ] && break; sleep 1; done
sleep 4; taskkill //F //T //PID "$(cat /proc/$P/winpid)" > /dev/null 2>&1; wait $P 2>/dev/null
echo "resume: killed after $(ls -d work/spike/resume/checkpoint-* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
$LF train lf_kanana_qlora.yaml $RES > "$OUT/train-resume2.log" 2>&1; echo "resume2 rc=$?"
grep -E "Resuming training|global_step|train_runtime" "$OUT/train-resume2.log" | head -4
ls work/spike/resume
