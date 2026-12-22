`graph.stream`은 **그래프 단위**로 결과를 받고, `astream_events`는 그래프 안의 **모든 Runnable 실행 이벤트**(LLM, 툴, 체인 등)를 받습니다. 지금 문제처럼 노드 단위 진행 상황이나 interrupt를 처리하려면 `stream`이면 충분합니다.


> 주요 스트리밍 API 비교

| API                      | 주요 역할                 |
| ------------------------ | --------------------- |
| `graph.invoke()`         | 그래프 실행 후 최종 결과 반환     |
| `graph.ainvoke()`        | 비동기 그래프 실행 후 최종 결과 반환 |
| `graph.stream()`         | 동기 스트리밍               |
| `graph.astream()`        | 비동기 스트리밍              |
| `graph.astream_events()` | 비동기 이벤트 스트리밍          |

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


---


아래는 앞서 설명한 내용을 그대로 활용할 수 있도록 **Markdown 문서 형식**으로 정리한 것입니다.

# LangGraph의 `astream_events()` 소개

## 1. 개념

LangGraph의 `astream_events()`는 **그래프가 실행되는 동안 발생하는 다양한 이벤트를 실시간으로 전달받는 기능**이다.

단순히 최종 결과를 반환받는 것이 아니라, 그래프 내부에서 어떤 노드가 실행되고 있는지, LLM이 호출되었는지, Tool이 실행되었는지, 토큰이 생성되는지 등을 이벤트 단위로 확인할 수 있다.

주요 활용 목적은 다음과 같다.

- LLM 응답을 실시간으로 스트리밍
- Agent의 Tool 호출 과정 모니터링
- LangGraph 노드 실행 상태 추적
- 실행 로그 및 디버깅
- 프론트엔드에 작업 진행 상황 전달(SSE 등)

참고로 LangGraph에서 사용하는 정확한 API는 일반적으로 `astream_events()`이다.

## 2. 기본 개념 및 실행 흐름

`astream_events()`는 그래프 실행 과정에서 발생하는 이벤트를 비동기 Iterator 형태로 전달한다.

> LangGraph 실행 흐름
```
Graph 실행 시작
    |
    v
Node A 실행
    |-- on_chain_start --> on_chain_end
    |
    v
LLM 호출
    |-- on_chat_model_start --> on_chat_model_stream --> on_chat_model_end
    |
    v
Tool 실행
    |-- on_tool_start --> on_tool_end
    |
    v
Graph 실행 완료

[각 실행 단계에서 이벤트를 실시간 수신]
```

각 실행 단계에서 발생하는 이벤트를 실시간으로 수신할 수 있다.

## 3. 주요 이벤트 종류

`astream_events()`는 이벤트 이름을 통해 어떤 작업이 발생했는지 구분한다.

| 이벤트                    | 설명                  |
| ---------------------- | ------------------- |
| `on_chain_start`       | Chain 또는 Node 실행 시작 |
| `on_chain_end`         | Chain 또는 Node 실행 완료 |
| `on_chain_error`       | Chain 또는 Node 실행 오류 |
| `on_chat_model_start`  | Chat Model 호출 시작    |
| `on_chat_model_stream` | LLM 토큰 생성           |
| `on_chat_model_end`    | Chat Model 호출 완료    |
| `on_tool_start`        | Tool 실행 시작          |
| `on_tool_end`          | Tool 실행 완료          |
| `on_tool_error`        | Tool 실행 오류          |
| `on_custom_event`      | 사용자 정의 이벤트          |

### 이벤트 데이터 구조

이벤트는 일반적으로 다음과 같은 Dictionary 형태로 전달된다.

```
{
    "event": "on_chat_model_stream",
    "name": "ChatOpenAI",
    "run_id": "...",
    "parent_ids": [],
    "tags": [],
    "metadata": {},
    "data": {
        "chunk": ...
    }
}
```

주요 필드는 다음과 같다.

|필드|설명|
|---|---|
|`event`|발생한 이벤트 종류|
|`name`|이벤트를 발생시킨 Runnable 이름|
|`run_id`|해당 실행의 고유 ID|
|`parent_ids`|상위 실행의 ID|
|`tags`|실행에 지정된 태그|
|`metadata`|실행 관련 메타데이터|
|`data`|이벤트별 실제 데이터|

## 4. 기본 사용 예제

다음은 LangGraph 실행 중 발생하는 이벤트를 실시간으로 출력하는 예제이다.

```python
async def run_graph():
    async for event in graph.astream_events(
        {"question": "LangGraph란 무엇인가?"},
        version="v2"
    ):
        event_type = event["event"]
        event_name = event["name"]
        event_data = event["data"]

        print(f"[{event_type}] {event_name}")

        # LLM 토큰 스트리밍
        if event_type == "on_chat_model_stream":
            chunk = event_data.get("chunk")

            if chunk and chunk.content:
                print(chunk.content, end="", flush=True)

        # Tool 실행 시작
        elif event_type == "on_tool_start":
            print("Tool 실행:", event_data.get("input"))

        # Tool 실행 완료
        elif event_type == "on_tool_end":
            print("Tool 결과:", event_data.get("output"))
```

실행하면 다음과 같은 형태로 이벤트를 확인할 수 있다.

```
[on_chain_start] LangGraph
[on_chain_start] agent
[on_chat_model_start] ChatOpenAI
[on_chat_model_stream] ChatOpenAI
LangGraph는 에이전트 기반의 워크플로우를...
[on_chat_model_end] ChatOpenAI
[on_tool_start] search
Tool 실행: {'query': 'LangGraph'}
[on_tool_end] search
[on_chain_end] agent
[on_chain_end] LangGraph
```

실제 이벤트 순서와 이름은 그래프 구성 및 사용 모델에 따라 달라진다.

## 5. 특정 이벤트만 필터링하기

모든 이벤트를 수신할 필요는 없다.

`include_types`, `include_names`, `include_tags` 등을 사용하면 원하는 이벤트만 수신할 수 있다.

```python
async for event in graph.astream_events(
    {"question": "LangGraph란?"},
    version="v2",
    include_types=["chat_model"]
):
    if event["event"] == "on_chat_model_stream":
        chunk = event["data"]["chunk"]

        if chunk.content:
            print(chunk.content, end="")
```

주요 필터 옵션은 다음과 같다.

|옵션|용도|
|---|---|
|`include_types`|특정 Runnable 타입만 수신|
|`include_names`|특정 이름의 Runnable만 수신|
|`include_tags`|특정 태그가 지정된 Runnable만 수신|
|`exclude_types`|특정 타입 제외|
|`exclude_names`|특정 이름 제외|
|`exclude_tags`|특정 태그 제외|

## 6. `astream()`과 `astream_events()` 차이

LangGraph에는 여러 스트리밍 방식이 있다. 특히 `astream()`과 `astream_events()`의 차이를 이해하는 것이 중요하다.

|구분|`astream()`|`astream_events()`|
|---|---|---|
|목적|그래프 실행 결과 스트리밍|세부 실행 이벤트 스트리밍|
|주요 옵션|`stream_mode`|`version`|
|노드 상태|지원|이벤트로 확인|
|LLM 토큰|지원|지원|
|Tool 실행 추적|가능|세부 이벤트 제공|
|사용자 정의 이벤트|`custom` 모드|v2 지원|
|특징|비교적 간결|세밀한 실행 추적|

### `astream()` 예제

```python
async for chunk in graph.astream(
    {"question": "LangGraph란?"},
    stream_mode="updates"
):
    print(chunk)
```

`stream_mode`에는 다음과 같은 옵션이 있다.

|옵션|설명|
|---|---|
|`values`|각 단계 실행 후 전체 State 반환|
|`updates`|각 노드에서 변경된 State 반환|
|`messages`|LLM 메시지 및 토큰 스트리밍|
|`custom`|사용자 정의 이벤트 수신|
|`debug`|상세 디버깅 정보 수신|

즉, `astream()`은 그래프의 상태 변화나 결과를 확인하는 데 적합하고, `astream_events()`는 실행 내부에서 발생하는 이벤트를 상세하게 추적하는 데 적합하다.

## 7. FastAPI SSE와 연동하기

실제 Agentic RAG 시스템에서는 `astream_events()`를 FastAPI SSE와 연결하면 유용하다.

### 전체 실행 흐름

```
Next.js Frontend
    |
    | EventSource / SSE 수신
    v
FastAPI
    |
    | StreamingResponse
    v
LangGraph
    |
    | astream_events(version="v2")
    v
실행 이벤트 발생
    |
    +-- node_start
    |
    +-- token
    |
    +-- tool_start
    |
    +-- tool_end
    |
    +-- node_end
    |
    +-- complete
```

### FastAPI 구현 예제

```python
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()


@app.get("/chat/stream")
async def chat_stream(question: str):

    async def event_generator():

        async for event in graph.astream_events(
            {"question": question},
            version="v2"
        ):
            event_type = event["event"]

            # LLM 토큰
            if event_type == "on_chat_model_stream":
                chunk = event["data"].get("chunk")

                if chunk and chunk.content:
                    data = {
                        "type": "token",
                        "content": chunk.content
                    }

                    yield (
                        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    )

            # Tool 실행
            elif event_type == "on_tool_start":
                data = {
                    "type": "tool_start",
                    "name": event["name"]
                }

                yield f"data: {json.dumps(data)}\n\n"

            # Tool 완료
            elif event_type == "on_tool_end":
                data = {
                    "type": "tool_end",
                    "name": event["name"]
                }

                yield f"data: {json.dumps(data)}\n\n"

        yield 'data: {"type": "complete"}\n\n'

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )
```

실제 서비스에서는 연결 종료 처리, 예외 이벤트, 중복 토큰 방지, 하트비트 등도 고려해야 합니다.

- 클라이언트 연결 종료 처리
- 예외 발생 시 오류 이벤트 전달
- 중복 토큰 방지
- SSE 하트비트 전송
- 작업 취소 및 타임아웃 처리

## 8. 주요 스트리밍 API 비교

| API                      | 주요 역할                 |
| ------------------------ | --------------------- |
| `graph.invoke()`         | 그래프 실행 후 최종 결과 반환     |
| `graph.ainvoke()`        | 비동기 그래프 실행 후 최종 결과 반환 |
| `graph.stream()`         | 동기 스트리밍               |
| `graph.astream()`        | 비동기 스트리밍              |
| `graph.astream_events()` | 비동기 이벤트 스트리밍          |

## 9. 정리

- `astream()`은 그래프의 State 변화와 메시지 등을 스트리밍한다.
- `astream_events()`는 노드, LLM, Tool 등의 실행 이벤트를 상세하게 추적한다.
- FastAPI SSE와 연동하면 Agent 실행 과정과 LLM 응답을 프론트엔드에 실시간 전달할 수 있다.

### 참고 문서

- [LangGraph Streaming API](https://docs.langchain.com/oss/python/langgraph/streaming)
- [LangChain astream_events API](https://python.langchain.com/api_reference/core/runnables/langchain_core.runnables.base.Runnable.html#langchain_core.runnables.base.Runnable.astream_events)

> 참고: `astream_events(version="v2")`는 LangChain Runnable 이벤트 스트리밍 API이다. 최신 LangGraph 프로젝트에서는 `astream()`과 `stream_mode` 조합도 적극적으로 활용하는 것이 좋다.

SSE 예제에 오류 처리를 추가해줘이벤트 버전별 차이를 명확히 정리해줘

---

## 정리

이번 튜토리얼에서는 LangGraph의 다양한 스트리밍 모드를 살펴보았습니다.

**핵심 내용:**
- `stream_mode="values"` 를 사용하면 각 단계의 전체 상태를 확인할 수 있습니다.
- `stream_mode="updates"` 를 사용하면 각 노드에서 변경된 업데이트만 효율적으로 확인할 수 있습니다.
- `stream_mode="messages"` 를 사용하면 LLM 의 토큰 단위 실시간 스트리밍이 가능합니다.
- `astream_events(version="v2")` 를 사용하면 이벤트 단위로 세밀한 제어가 가능하며, 태그 기반 필터링도 지원합니다.
- `astream_events(version="v3")` 는 실행 스트림 객체를 반환하며, `messages` / `subgraphs` / `output` 프로젝션으로 원하는 관점만 간결하게 소비할 수 있습니다 (beta).
- 서브그래프 스트리밍 시 `subgraphs=True` 옵션으로 내부 업데이트를 포함하거나 생략할 수 있습니다.

이러한 스트리밍 모드를 적절히 활용하면, 사용자 경험을 향상시키는 실시간 응답 시스템을 구축할 수 있습니다.