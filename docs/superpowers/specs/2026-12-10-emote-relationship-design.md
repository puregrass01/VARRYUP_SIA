# `emote` 브랜치 설계 문서 — 호감도·감정·표정 기반 동적 응답 아키텍처

작성일: 2026-12-10  
브랜치: `emote` (base: `main`)

## 1. 목적 (Intent & Why)
- `puregrass01/VARRYUP_SIA`의 M.O.E 픽시 로컬 챗봇(`Kanana-2-3B` + `llama-server` + .NET 10 `ExaChat`)에서 유저가 대화로 **감정, 말투(어조) 변화, 표정(emote), 관계 단계**를 동적으로 변화시키고, 그 상태를 **캐릭터별 JSON 파일**로 영속 관리한다.
- 답변 생성 **직전(Pre-Reply)** 에 유저 발화의 뉘앙스를 구조화 판정해 **당해 턴의 표정과 답변 어조에 즉시 반영**함으로써, 내부 판정과 실제 캐릭터 대사가 어긋나는 현상(`heartmorrow`가 해결한 핵심 문제)을 없앤다.

## 2. 목표 / 비목표 / 금지선 (Goals / Non-Goals / Anti-Goals)
- **목표 (Goals)**
  1. `heartmorrow`의 **7차원 관계 모델**(`affection`, `trust`, `chemistry`, `comfort`, `respect` → 5축 평균 `warmth` + 독립 `curiosity`, `tension`, 각 `0..100` 정수 클램핑)과 **6단계 친밀도 밴드**(`near-strangers` → `acquaintances` → `warming-up` → `getting-close` → `close` → `sweethearts`)를 C# 단일 진실 상태 머신으로 구현한다.
  2. 캐릭터별 JSON 파일(`relationships/<픽시>.json`)에 수치·단계·감정·표정·플래그를 원자적(임시파일 + 교체) 저장하고, 외부/게임 이벤트에서도 동일 JSON을 읽고 수정할 수 있게 한다.
  3. **Pre-Reply 동기 판정**으로 매 턴 답변 전에 델타·감정·표정을 확정 → 상태 갱신 이벤트(`StateUpdated`) 발행 → `ExaChatClient.State`에 1줄 `[상태]` 주입 → 10~40자 순수 대사를 스트리밍한다.
  4. Python(`moe/`)과 C#(`ExaChat`)이 단일 어휘 파일(`moe/format/state_vocab.json`)을 공유해 학습-추론 형식 정합성을 보장하고, `INPUT_FORMAT.md`·`tsv_to_turns.py`·`eval_questions.tsv`를 함께 갱신한다.
  5. 오프라인 단위 테스트(`--emotetest`), 라이브 연동 테스트(`--emotelive`), `moe` 스크립트 `--check`를 모두 통과한다.
- **비목표 (Non-Goals)**
  - 기존 7기 픽시 LoRA 재학습이나 합성 데이터 증강 (`moe/README.md §0 #2` 준수).
  - 별도 GUI/웹 앱 구축 (게임 클라이언트가 바로 소비할 C# API·CLI·JSON 인터페이스 제공).
  - 외부 NuGet 패키지 추가 (`.NET 10` 기본 라이브러리 + `System.Text.Json.Nodes`, Native AOT 호환 유지).
  - `heartmorrow`의 NSFW/비극(`despair`)/월드 시뮬레이션(날씨·주식·소셜 가십) 기능 이식.
- **금지선 (Anti-Goals)**
  - 대사 안에 호감도 숫자(`affection=72` 등)나 JSON 조각이 새어 나오는 것.
  - 매 턴 `system` 프롬프트를 변경해 `llama-server` KV 캐시를 파괴하는 것.
  - Pre-Reply 판정 실패/타임아웃/잘못된 JSON 때문에 유저 대화가 에러로 중단되거나 스탯이 폭주(`+50` 등)하는 것.
  - 기존 `ExaChatClient` / `ChatModelHost` API 및 `--selftest`·`tsv_to_turns.py --check` 하위 호환이 깨지는 것.

## 3. 채택한 방식과 대안 비교 (Approaches)
- **방식 1 (턴 전 0ms 규칙 + 턴 후 비동기 평가)**: TTFT는 가장 빠르나 미묘한 대화 뉘앙스가 다음 턴부터 반영됨 → 미채택.
- **방식 2 (채택 — C# 상태 머신 + Pre-Reply 동기 판정)**: 답변 전 경량 JSON Schema 판정으로 **당해 턴의 표정과 답변 어조에 즉시 반영** + C# 클램핑/fail-safe로 3B 모델 안정성 확보.
- **방식 3 (단일 패스 인라인 태그 출력)**: 기존 v1~v3 LoRA 전면 재학습 필요 + `moe/` 합성 금지 규칙과 충돌 → 미채택.

## 4. 핵심 아키텍처 상세

### 4.1 공용 어휘 단일화 (`moe/format/state_vocab.json`)
Python(`tsv_to_turns.py`)과 C#(`StateVocab.cs`)이 같은 JSON 파일을 읽는다.
- **6단계 친밀도 밴드 (`stages`)**:
  - `near-strangers` (`minWarmth: 0`): `처음 만난 사이` — `예의 바르고 조심스럽게, 거리감 유지`
  - `acquaintances` (`minWarmth: 10`): `아는 사이` — `가볍고 친절하게, 아직은 선을 지킴`
  - `warming-up` (`minWarmth: 25`): `조금 친해짐` — `편안하고 장난기 섞어, 호감을 드러내기 시작`
  - `getting-close` (`minWarmth: 45`): `가까운 사이` — `친근하고 다정하게, 속마음을 조금씩 열음`
  - `close` (`minWarmth: 65`): `깊은 신뢰` — `애정과 믿음이 묻어나게, 따뜻하고 솔직하게`
  - `sweethearts` (`minWarmth: 82`): `특별한 사이` — `깊은 애정과 친밀함을 자연스럽게 표현`
- **감정 (`emotions`, 10종)**: `평온`, `기쁨`, `설렘`, `고마움`, `호기심`, `서운함`, `화남`, `경계`, `걱정`, `질투`
- **표정 (`expressions`, 8종)**: `neutral` (`무표정`), `smile` (`미소`), `blush` (`수줍음`), `excited` (`신남`), `shy` (`부끄러움`), `sad` (`슬픔`), `angry` (`화남`), `surprised` (`놀람`)
- **긴장·관계 위기 규칙**:
  - `tension >= 60`: 단계 어조 뒤에 `"지금은 긴장·불편함이 있어 차갑고 짧게 반응"` 결합.
  - `onTheRocks` / `brokenUp`: `everAttached` (`warmth >= 45` 도달 이력) 이후 위기 시 `onTheRocks` → 지속/치명적 악화 시 `brokenUp` (`breakupCount` 누적, 회복 시 흉터 스텝만큼 임계치 상향).

### 4.2 영속 관계 JSON 스키마 (`relationships/<픽시>.json`)
```json
{
  "schemaVersion": 1,
  "characterId": "라비",
  "storyVersion": "v1",
  "stats": {
    "affection": 5, "trust": 5, "chemistry": 5, "comfort": 5, "respect": 5,
    "curiosity": 10, "tension": 0
  },
  "warmth": 5.0,
  "stage": "near-strangers",
  "stageLabel": "처음 만난 사이",
  "emotion": "평온",
  "expression": "neutral",
  "flags": { "offended": false, "onTheRocks": false, "brokenUp": false, "breakupCount": 0, "everAttached": false },
  "turnCount": 0,
  "lastNote": "",
  "updatedAtUtc": "2026-12-10T09:00:00Z"
}
```

### 4.3 1턴 실행 파이프라인 (`EmoteChatSession` — Pre-Reply 동기 판정)
1. **세션 락 & JSON 재로드**: `SemaphoreSlim` 획득 후 디스크의 `relationships/<픽시>.json`이 외부에서 수정되었으면 최신 `stats`를 다시 읽어 `warmth`/`stage`를 재계산.
2. **0ms 규칙 프리스크린 (`PreTurnJudge.Prescreen`)**: `state_vocab.json` `reactions[].pattern` 정규식(적대·사과·선물·칭찬·호감·감사). 여러 개가 맞으면 engagement 가 가장 낮은 것(부정 우선).
3. **Pre-Reply 경량 판정 (`PreTurnJudge`)**: `llama-server`에 `temperature: 0`, `response_format` JSON Schema로 `{ category, emotion, expression }` 만 요청. `category` 는 `reactions` 의 key(일상·칭찬·호감표현·선물·위로·사과·무시·적대), 프롬프트는 반응별 설명 + `example` 소수 예시 + 직전 2쌍. 스탯 변화량·engagement 는 반응표가 정한다. 규칙이 부정 신호를 잡았거나 긍정 규칙을 LLM 이 부정으로 뒤집으면 규칙 우선. 실패/타임아웃/잘못된 JSON 이면 규칙 결과(없으면 변화 없음)로 폴백.
4. **상태 갱신·저장·이벤트 발행**: `RelationshipState.ApplyTurn()`이 델타 클램핑 및 전이 처리 후 원자적 JSON 저장 → **`StateUpdated` 이벤트를 스트리밍 직전에 발행** → `ExaChatClient.State`에 1줄 `[상태]` 문자열 주입(숫자 비노출).
5. **본 응답 스트리밍**: `ExaChatClient.StreamAsync()`가 `system` 프롬프트 KV 캐시를 보존한 채 10~40자 순수 대사를 스트리밍.

## 5. 확정된 기본 설계 결정
1. **저장소 위치**: `C:\Users\bssho\Downloads\VarryUpBackend\VARRYUP_SIA` (`emote` 브랜치).
2. **스탯 모델**: 7차원(`affection`, `trust`, `chemistry`, `comfort`, `respect`, `curiosity`, `tension`) + 6단계(`0/10/25/45/65/82`).
3. **표정/감정 세트**: `state_vocab.json`에 정의된 표정 8종·감정 10종 (파일 편집으로 확장 가능).
4. **말투 변화 방식**: 픽시 카드의 기본 호칭·존대/반말은 보존하고 관계·긴장 기반 어조 가이드를 `[상태]` 줄로 전달.
5. **Pre-Reply 타임아웃**: 기본 5초, 실패 시 0ms 규칙 폴백.

## 6. 변경 기록 (2026-12-11, 라이브 검증 결과)

`--emotelive` (Kanana-2-3B Q4_K_M 베이스 + 라비 카드, RTX 3060, llama-server b12977 `-np 1`) 로 처음 설계(판정기가 7축 델타를 직접 출력)를 돌린 결과:

- 칭찬·선물·사과 모두 `engagement=-3`, 델타 전부 0, `평온/neutral` (스키마 첫 값으로 붕괴). 사과에 긴장 +6. 판정 1회 약 1.4초(들여쓴 JSON).
- `engagement=-3` 이 매 턴 고정이라 애착 후 OnTheRocks 상태에서는 어떤 말이든 즉시 BrokenUp.

→ 판정기를 **발화 유형 분류**로 바꿈 (§4.3). 같은 조건에서 칭찬→기쁨/smile, 선물→고마움/smile, 적대→화남/angry(긴장 +6), 사과→shy(긴장 -4), 무시→서운함/sad, 고백→설렘/blush. 판정 약 0.2초, 첫 토큰 약 0.26초.

- 단일 슬롯에서도 판정 호출 뒤 본 응답이 카드+기록 KV 를 재사용함(재사용 178~368토큰): llama-server `--cache-ram`(기본 8192MiB)이 메인 대화 상태를 저장·복원. 그래서 판정도 `cache_prompt: true` 로 고정 앞부분(설명+예시)을 재사용.
- 새 관계의 시작 단계 = `versionDefaultStage` (v2 → 조금 친해짐). `tsv_to_turns.py --include-emote` 학습 태그와 같은 `[상태]` 문자열 (`--emotetest` 가 글자 단위로 확인).
- 단계 진행 속도는 `reactions[].delta` 로 조절 (현재 긍정 발화 1회 ≈ warmth +1).
