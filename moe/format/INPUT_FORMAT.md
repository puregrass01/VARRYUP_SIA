# 입력 형식 (학습 = 런타임 동일)

학습 샘플과 게임 런타임 요청은 **같은 형식**이어야 한다. 다르면 학습한 말투가 실제 대화에서 흔들린다.

## 메시지 구성

| 역할 | 내용 | 규칙 |
|---|---|---|
| system | `moe/cards/<픽시>.txt` 전문 | 픽시당 1장, 버전 무관 고정 → llama-server 프롬프트 캐시 재사용 |
| user (히스토리) | 이전 턴 원문 | `[상태]`·`[기억]` 없음 |
| user (마지막) | `[상태] …` → (선택) `[기억] …` → 대화 줄 | 아래 참고 |
| assistant | 픽시 대사 | 10~40자, 학습 데이터도 40자 초과 제외(`--max-chars 40`) |

히스토리는 이전 최대 6쌍 + 이번 턴 (Chatbotmodel `ExaChatClient.MaxHistoryPairs` 와 동일).
system 은 카드 파일을 LF·앞뒤 공백 제거로 읽은 것 (`ExaChatClient` 가 CRLF 를 LF 로 바꾸고 Trim — Windows 체크아웃은 CRLF).

## 마지막 user 턴

```
[상태] 버전=v1
[기억] (선택) 지식 그래프에서 뽑은 사실 1~5줄, 클리어한 범위 안에서만
[지문] 화자 없는 서술
[장면] 카나: 다른 화자의 대사
플레이어: 플레이어 대사
```

확장 감정·호감도 런타임(`ExaChat` `EmoteChatSession`, 또는 `--include-emote` 학습)에서는 `[상태]` 한 줄에 관계 단계·감정·표정·어조 지침이 함께 붙는다. 닫힌 어휘와 임계치는 `moe/format/state_vocab.json` 을 Python 과 C# 이 공유한다.

```
[상태] 버전=v1 | 관계=조금 친해짐 | 감정=설렘 | 표정=미소 | 어조=편안하고 장난기 섞어, 호감을 드러내기 시작
```

- `[상태]`: `버전`=적용 중인 LoRA 버전(v1~v4). 조건은 `moe/versions/version_boundaries.tsv` 의 `조건` 열(학습은 그 행, 런타임은 게임 진행으로 고른 행).
  - 동적 감정·표정 런타임에서는 `PreTurnJudge` 가 답변 생성 직전(Pre-Reply) 유저 발화를 `state_vocab.json` 의 `reactions` 유형(일상·칭찬·호감표현·선물·위로·사과·무시·적대) 중 하나로 판정하고, 그 유형의 변화량으로 `RelationshipState` 를 갱신하고, `relationships/<픽시>.json` 에 7차원 스탯(`affection`, `trust`, `chemistry`, `comfort`, `respect`, `curiosity`, `tension`)·`warmth`·`stage`·`emotion`·`expression`·`flags` 를 원자적으로 저장한 뒤 위 `[상태]` 줄을 `ExaChatClient.State` 에 채운다.
  - 수치(`72` 등)는 `[상태]` 나 대사에 절대 넣지 않으며, `system` 프롬프트(픽시 카드)는 변경하지 않아 `llama-server` KV 캐시를 그대로 재사용한다.
- `[기억]`: 이번 1차 학습 데이터에는 넣지 않는다(지식 그래프 미구축). 지식 그래프를 붙일 때 학습 데이터에도 같은 블록을 넣어 재학습한다.
- 런타임 채팅에서는 `[장면]`/`[지문]` 없이 `플레이어: <입력>` 한 줄이 기본.
- 런타임(단순): `ExaChatClient.State = "[상태] 버전=v1"` 로 두고 `AskAsync("플레이어: <입력>")`. `State` 는 보내는 마지막 user 턴 앞에만 붙고 history 에는 남지 않는다.
- 런타임(동적 호감도·표정): `EmoteChatSession.StreamTurnAsync("<입력>")` 를 호출하면 Pre-Reply 판정 → `relationships/<픽시>.json` 저장 → `StateUpdated` 이벤트 발행 → `[상태]` 갱신 → 대사 스트리밍 순으로 처리된다.

## 플레이어 이름

- 데이터·출력 어디에도 실제 닉네임을 쓰지 않는다. 대본의 플레이어 화자는 `Player`, 본문 속 이름은 `*player*`.
- 모델이 `*player*` 를 출력하면 게임 쪽이 표시 직전에 닉네임으로 바꾼다.

## 학습 파일

`moe/scripts/tsv_to_turns.py` 출력 = LlamaFactory sharegpt `*.turns.jsonl` (샘플마다 마지막 assistant 턴만 학습, `mask_history: true`).
예시: `moe/format/sample.turns.jsonl`.
