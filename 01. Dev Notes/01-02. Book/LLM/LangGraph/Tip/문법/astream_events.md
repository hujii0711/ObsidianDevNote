`graph.stream`은 **그래프 단위**로 결과를 받고, `astream_events`는 그래프 안의 **모든 Runnable 실행 이벤트**(LLM, 툴, 체인 등)를 받습니다. 지금 문제처럼 노드 단위 진행 상황이나 interrupt를 처리하려면 `stream`이면 충분합니다.

## `graph.stream` / `graph.astream`

LangGraph 전용 API입니다. `stream_mode`로 무엇을 받을지 정합니다.

| stream_mode | 받는 것 |
|---|---|
| `"values"` | 각 스텝이 끝난 뒤의 **전체 state** |
| `"updates"` | 각 노드가 반환한 **변경분만** (`{"write_draft": {...}}`) |
| `"messages"` | LLM **토큰 단위** 청크와 메타데이터 (어떤 노드에서 나왔는지 등) |
| `"custom"` | 노드 안에서 `get_stream_writer()`로 직접 보낸 데이터 |
| `"debug"` | 실행 정보를 최대한 자세히 |

```python
for chunk in graph.stream(inputs, config, stream_mode="updates"):
    print(chunk)
# {'write_draft': {'draft': '...'}}
# {'__interrupt__': (Interrupt(value={...}),)}   ← interrupt도 여기로 옴
```

모드를 여러 개 함께 지정할 수도 있습니다. 이때는 `(mode, chunk)` 튜플로 나옵니다.

```python
for mode, chunk in graph.stream(inputs, config, stream_mode=["updates", "messages"]):
    ...
```

## `graph.astream_events`

LangChain Runnable 공통 API로, **async 전용**입니다. 그래프 안에서 실행되는 모든 컴포넌트의 시작, 스트림, 종료 이벤트를 하나의 흐름으로 보내줍니다.

```python
async for event in graph.astream_events(inputs, config, version="v2"):
    kind = event["event"]
    if kind == "on_chat_model_stream":
        print(event["data"]["chunk"].content, end="")
    elif kind == "on_tool_start":
        print(f"\n[tool] {event['name']} {event['data'].get('input')}")
```

자주 쓰는 이벤트는 `on_chain_start/end`, `on_chat_model_start/stream/end`, `on_tool_start/end`, `on_retriever_*`, `on_custom_event`입니다. `include_names`, `include_tags`, `include_types`로 필터링할 수 있습니다.

## 비교

| | `stream` | `astream_events` |
|---|---|---|
| 단위 | 그래프 스텝/노드 | 개별 Runnable 이벤트 |
| sync 지원 | O (`stream`, `astream` 둘 다 있음) | async만 |
| 출력 양 | 적고 구조가 단순 | 많음 (필터링 필요) |
| 토큰 스트리밍 | `stream_mode="messages"` | `on_chat_model_stream` |
| 툴 시작/종료 추적 | 직접 하기 어려움 | 기본 제공 |
| interrupt 확인 | `__interrupt__` 키로 바로 보임 | 이벤트에서 직접 찾아야 함 |
| 오버헤드 | 낮음 | 상대적으로 높음 |

## 언제 무엇을 쓰나

- **노드 진행 상황, state 변화, interrupt 처리**: `stream(stream_mode="updates")`를 쓰세요.
- **채팅 UI에서 토큰 스트리밍**: `stream(stream_mode="messages")`를 쓰세요. 예전에는 이 용도로 `astream_events`를 많이 썼지만, 지금은 `messages` 모드가 더 간단하고 가볍습니다.
- **툴 호출 시작/종료, 중첩된 체인 내부까지 세밀하게 추적**: `astream_events`를 쓰세요.

지금 그래프(`write_draft → human_review → publish`)라면 `stream_mode=["updates", "messages"]` 조합으로 초안 토큰 스트리밍과 interrupt 감지를 함께 처리할 수 있습니다.
