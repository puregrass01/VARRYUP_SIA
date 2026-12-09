# moe/ — M.O.E 픽시 에피소드 대본 → Kanana LoRA 학습 데이터

게임 *Master of Eternity* 의 픽시(캐릭터) 35기를 이 저장소의 Kanana-2-3B QLoRA 파이프라인(`lf.py`, `lf_kanana_qlora.yaml`)으로
학습하기 위한 데이터와 로더. 대본은 유튜브 픽시 에피소드 영상을 OCR한 것이다. **LLM 작업자는 이 문서를 작업 지시서로 따른다.**
한국어로 보고하고, 식별자·로그·수치는 원문 그대로 쓴다.

## 0. 절대 규칙

1. 실제 플레이어 닉네임을 어디에도 쓰지 않는다. 플레이어 화자는 `Player`, 본문 속 이름은 `*player*`.
2. 합성 데이터 증강 금지. 학습 데이터는 `moe/dataset/` 대본에서만 만든다. LLM으로 대사를 지어내거나 늘리지 않는다. `stage_data.py --replay`(exa 합성 대화)도 쓰지 않는다.
3. 스포일러 제한: 어떤 버전의 학습 데이터도 `versions/version_boundaries.tsv` 범위를 넘지 않는다.
4. 사실은 카드에, 말투는 LoRA에. 따로 학습한 LoRA를 합산하지 않는다(`docs/story-lora-strategy.md`).
5. 평가는 서빙 경로(Q4_K_M 베이스 + q8_0 LoRA, llama-server)로 한다.

## 1. 들어 있는 것

| 경로 | 내용 |
|---|---|
| `dataset/episodes/<픽시>/ep_NN.tsv` | 에피소드 대본 (열: 시각·화자·일러스트·본문). NN=1~4 일반, 9 히든 |
| `dataset/episodes_index.tsv` | 픽시·번호·종류·제목·원본 영상ID·구간·줄 수 |
| `dataset/pixie_roster.tsv` | 픽시 35기: 원본번호·model_id·OCR 상태·본인 대사 줄 수 |
| `dataset/speaker_alias.tsv` | OCR 화자명 오인식 → 정규 이름 (비어 있음, 발견 시 추가) |
| `cards/<픽시>.txt` | 프롬프트 카드 35장 (TODO 상태 — §3에서 작성) |
| `versions/version_boundaries.tsv` | 픽시×버전 경계 (기본 제안값) |
| `format/INPUT_FORMAT.md`, `sample.turns.jsonl` | 학습 = 런타임 입력 형식 |
| `eval/eval_questions.tsv` | 고정 평가 질문 25개와 합격 기준 |
| `scripts/build_dataset.py` | OCR 원본 → `dataset/` (OCR이 늘면 원본 PC에서 다시 실행) |
| `scripts/tsv_to_turns.py` | `dataset/` → LlamaFactory `*.turns.jsonl` + `dataset_info.json` |

현재 데이터: 영상 5편 = 레아스·퓨리스·에밀리·지니·라비 각 에피소드 1~4 + 히든 9 (25편). 나머지 30기는 OCR 대기.

| 픽시 | model_id | 본인 대사 줄 | 샘플 v1(ep1,2) | 샘플 v3(ep1~4,9) |
|---|---|---|---|---|
| 레아스 | 101 | 179 | 36 | 113 |
| 에밀리 | 102 | 165 | 15 | 126 |
| 퓨리스 | 103 | 211 | 42 | 122 |
| 지니 | 104 | 149 | 13 | 89 |
| 라비 | 105 | 221 | 62 | 148 |

(샘플 = 픽시 연속 발화 묶음, 60자 초과 제외. 수십~백여 개라 **이것만으로는 LoRA 학습에 부족** — 메인 스토리 대본 추가 또는 OCR 확대 후 학습. §5 참고.)

## 2. 준비

`docs/` 와 루트 README 의 환경 준비를 따른다. 추가로:
- `.venv-lf/pyvenv.cfg` 의 `home` 을 이 PC의 Python 3.12 경로로 고친다. 실행은 `.venv-lf\Scripts\python.exe` 와 `python lf.py ...` (옛 경로가 박힌 `activate.bat`·`llamafactory-cli.exe` 쓰지 않음).
- NVIDIA 드라이버 580 이상(cu130). RTX 30 미만(1080 Ti, T4)은 yaml `bf16: false` + `fp16: true`.

확인 (표준 라이브러리만 필요):
```
python moe/scripts/build_dataset.py --check
python moe/scripts/tsv_to_turns.py --check
```
둘 다 `OK`.

## 3. 작업 순서 (픽시 1기 단위: 레아스 → 퓨리스 → 에밀리 → 지니 → 라비)

1. **카드 작성** `cards/<픽시>.txt`: `dataset/episodes/<픽시>/` 를 전부 읽고 TODO 를 채운다. 성격·말투·1인칭·플레이어 호칭은 **대본에서 확인되는 것만**, 대사 인용으로 근거를 남긴다(작업 보고에). 사건·스포일러 사실은 넣지 않는다. 버전 무관 1장. TODO 0개여야 변환기가 돈다.
2. **화자 정규화**: 그 픽시 이름의 OCR 변형이 보이면 `dataset/speaker_alias.tsv` 에 `ocr<TAB>정규` 로 추가.
3. **데이터 생성** (저장소 루트에서):
   ```
   python moe/scripts/tsv_to_turns.py --pixie 레아스 --version v1 --out data
   ```
   → `data/레아스_v1.turns.jsonl`, `data/dataset_info.json` 에 `레아스_v1` 등록. 출력의 samples·dropped·길이 분포를 기록.
4. **학습**: `lf_kanana_qlora.yaml` 사본 `lf_레아스_v1.yaml` 에서 `dataset_dir: data`, `dataset: 레아스_v1`, `output_dir: saves/kanana-2-3b/lora/레아스_v1`. 나머지(r32, qwen3, enable_thinking false, mask_history true, 2 epoch) 유지. `python lf.py train lf_레아스_v1.yaml`.
5. **v2·v3**: `docs/story-lora-strategy.md` 의 버전 쌓기(v1 병합 bf16 → 그 위 QLoRA). 별도 학습 LoRA 합산 금지.
6. **GGUF**: `convert_lora_to_gguf.py` 로 q8_0 (rank 32 배수 유지).
7. **평가**: llama-server 에 베이스 Q4_K_M + `--lora-scaled <어댑터>:0`, 요청마다 비어 있지 않은 `lora` 필드. `eval/eval_questions.tsv` 를 `format/INPUT_FORMAT.md` 형식으로 보내 `eval/results/<픽시>_<버전>.tsv`(질문·응답·글자수·합격) 저장. `{미래용어}`/`{미래인물}` 은 그 버전 범위 밖 에피소드에서 고른다.
8. 보고: 샘플 수, 최종 loss, 합격 수, 불합격 사례, 소요 시간.

## 4. 완료 기준

- 픽시마다 카드 TODO 0개, 버전별 `.turns.jsonl`·어댑터·q8_0 GGUF, 평가 25문항 중 길이·캐릭터 유지·스포일러 문항 전부 합격.
- 산출물 어디에도 실제 닉네임 없음.

## 5. 열린 결정 (사용자에게 물을 것 — 임의로 정하지 말 것)

1. **데이터 양**: 에피소드만으로는 픽시당 89~148샘플. 메인 스토리 대본(OCR 완료분, 이 저장소에 없음)을 넣을지, 넣는다면 버전별 장 상한(`story_ch_max`)을 어떻게 둘지.
2. **버전 경계**: 기본 제안값 v1=episode_step 0-2(에피소드 1,2) / v2=3-5(~5) / v3=6-8(~8, 히든 9). 현재 에피소드는 1~4·9뿐이라 v2와 v3의 데이터 차이는 히든 9 하나.
3. 응답 길이: 학습 상한 `--max-chars` 60 vs 목표 10~40자.

## 6. 데이터 출처·한계

- 원본 PC에서 `scripts/build_dataset.py --src <scenario_ocr/out> --forbid <업로더명>` 으로 생성. OCR 단계에서 본문 닉네임은 이미 `*player*` 로 바뀌어 있다.
- 영상 `NcRr_5CPeIY` 히든 에피소드는 자동 판별이 `루시` 였으나 화자 집계(지니 37줄·루시 0줄)로 `지니` 로 고침(`FIX_PIXIE`).
- 퓨리스 4·라비 9는 구간을 수동 지정한 것.
- OCR 오인식이 남아 있다(화자명·본문). 대사는 게임 원문이며 저작권은 원저작자에게 있다.
