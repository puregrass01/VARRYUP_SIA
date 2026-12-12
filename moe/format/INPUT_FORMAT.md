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

- `[상태]`: `버전`=적용 중인 LoRA 버전(v1~v4). 조건은 `moe/versions/version_boundaries.tsv` 의 `조건` 열(학습은 그 행, 런타임은 게임 진행으로 고른 행).
- `[기억]`: 이번 1차 학습 데이터에는 넣지 않는다(지식 그래프 미구축). 지식 그래프를 붙일 때 학습 데이터에도 같은 블록을 넣어 재학습한다.
- 런타임 채팅에서는 `[장면]`/`[지문]` 없이 `플레이어: <입력>` 한 줄이 기본.
- 런타임: `ExaChatClient.State = "[상태] 버전=v1"` 로 두고 `AskAsync("플레이어: <입력>")`. `State` 는 보내는 마지막 user 턴 앞에만 붙고 history 에는 남지 않는다.
- 런타임 생성 설정 (moe, `eval_run.py` 의 `SAMPLING` 과 같게):
  `new ExaChatClient(http, card) { MaxTokens = 64, Temperature = 0.7, RepeatPenalty = 1.1, RepeatLastN = 64, HistoryReplyMaxChars = 40 }`.
  64토큰이면 40자 응답은 안 잘리고 반복 폭주는 끊긴다. history 에는 40자 안으로 정리한 응답만 남긴다(학습 응답 길이와 같게).

## 보호 장면

`dataset/protect/<픽시>.tsv` 행은 히스토리 없는 1턴 샘플로 같은 형식이 된다: system=카드, user=`[상태] 버전=vN\n플레이어: <질문>`, assistant=<응답>.
`버전` 열 = 그 행을 넣을 최소 버전 (비면 v1). 미끼·대조는 v1(모든 버전), 대본 대사에서 가져온 `세계` 행은 그 에피소드의 버전부터(ep1=v1, ep2~4=v2, ep9=v3).

## 플레이어 이름

- 데이터·출력 어디에도 실제 닉네임을 쓰지 않는다. 대본의 플레이어 화자는 `Player`, 본문 속 이름은 `*player*`.
- 모델이 `*player*` 를 출력하면 게임 쪽이 표시 직전에 닉네임으로 바꾼다.

## 학습 파일

`moe/scripts/tsv_to_turns.py` 출력 = LlamaFactory sharegpt `*.turns.jsonl` (샘플마다 마지막 assistant 턴만 학습, `mask_history: true`).
예시: `moe/format/sample.turns.jsonl`.
