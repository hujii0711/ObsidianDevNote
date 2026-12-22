
## 한눈에 비교

|호출|대상|도구 실행|입력|반환|
|---|---|---|---|---|
|`llm.invoke`|모델 단독|안 함 (요청만 생성)|메시지 리스트 또는 문자열|`AIMessage`|
|`agent.invoke`|`create_agent`로 만든 에이전트|자동|`{"messages": [...]}`|state dict|
|`graph.invoke`|직접 만든 `StateGraph`|직접 구성한 대로|`{"messages": [...]}`|state dict|

공통으로 쓸 도구와 모델부터 준비합니다.

```python
from langchain.tools import tool
from langchain.messages import HumanMessage
from config.model import load_llm


@tool
def get_weather(city: str) -> str:
    """도시의 현재 날씨를 반환합니다."""
    return f"{city}: 맑음, 18도"


tools = [get_weather]
llm = load_llm()
```

## 1. llm.invoke (모델 단독)

입력은 문자열이나 메시지 리스트이고, 반환은 `AIMessage` 하나입니다.

```python
# 도구 없이: 일반 대화
response = llm.invoke("대한민국의 수도는 어디야?")
print(response.content)  # 서울입니다.

# 도구 바인딩: 호출 요청만 생성, 실행은 안 됨
llm_with_tools = llm.bind_tools(tools)
ai_msg = llm_with_tools.invoke("서울 날씨 알려줘")
print(ai_msg.content)      # 보통 빈 문자열
print(ai_msg.tool_calls)   # [{'name': 'get_weather', 'args': {'city': 'Seoul'}, 'id': '...'}]
```

## 2. agent.invoke (create_agent)

도구 선택, 실행, 최종 답변까지 한 번에 처리하고, 결과는 `messages`가 담긴 dict입니다.

```python
from langchain.agents import create_agent

agent = create_agent(model=llm, tools=tools)

result = agent.invoke({"messages": [HumanMessage(content="서울 날씨 알려줘")]})

print(result["messages"][-1].content)  # 최종 답변: 서울은 맑고 18도입니다.

for msg in result["messages"]:         # 전체 과정 확인
    msg.pretty_print()
```

## 3. graph.invoke (직접 만든 LangGraph)

`StateGraph`로 노드와 엣지를 직접 구성한 경우입니다. 입출력 형태는 agent와 같습니다.

```python
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

llm_with_tools = llm.bind_tools(tools)


def call_model(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
graph = builder.compile()

result = graph.invoke({"messages": [HumanMessage(content="서울 날씨 알려줘")]})

print(result["messages"][-1].content)

for msg in result["messages"]:
    msg.pretty_print()
```

## 세 결과 비교

```python
# llm.invoke  → AIMessage 하나
type(response)            # AIMessage
response.content

# agent.invoke / graph.invoke → dict
type(result)              # dict
result["messages"]        # [HumanMessage, AIMessage(tool_calls), ToolMessage, AIMessage(최종)]
result["messages"][-1].content   # 최종 답변
```

## 정리

- `llm.invoke`는 **모델 한 번 호출**이라 도구를 실행하지 않고, 반환이 `AIMessage` 하나입니다.
- `agent.invoke`와 `graph.invoke`는 **루프를 돌며** 도구 실행과 최종 답변까지 처리하고, 반환은 전체 메시지가 담긴 state dict입니다.
- 에이전트와 직접 만든 그래프는 사실상 같은 구조이고, `create_agent`는 위 3번의 그래프 구성을 대신 해 주는 함수입니다.

임포트 경로는 설치된 langchain, langgraph 버전에 따라 다를 수 있습니다.

---

## invoke, stream

`invoke`는 그래프가 끝까지 실행된 뒤 **최종 상태 하나**를 한 번에 돌려주고, `stream`은 실행되는 **도중의 중간 결과를 하나씩** 흘려보내 줍니다. 둘 다 같은 그래프를 같은 방식으로 실행하며, 결과를 받는 시점과 형태만 다릅니다.

|       | `graph.invoke()` | `graph.stream()`      |
| ----- | ---------------- | --------------------- |
| 반환    | 최종 상태(dict) 1개   | 제너레이터 (여러 조각을 순차 반환)  |
| 반환 시점 | 모든 노드 실행이 끝난 후   | 노드가 끝날 때마다 즉시         |
| 용도    | 결과만 필요할 때        | 진행 상황 표시, 디버깅, 실시간 UI |

앞서 만든 예제로 비교해 보면 다음과 같습니다.

```python
# invoke: 끝난 뒤 최종 결과만
result = graph.invoke({"messages": [HumanMessage(content="안녕")]})
print(result["messages"])          # Human + AI 2개가 한 번에

# stream: 단계마다 하나씩
for chunk in graph.stream({"messages": [HumanMessage(content="안녕")]}):
    print(chunk)                   # {'chatbot': {'messages': [AIMessage(...)]}}
```

`stream`은 `stream_mode`에 따라 내용이 달라집니다.

- `"values"`: 각 단계 **직후의 전체 상태**입니다. 입력 상태(step 0)부터 나옵니다.
- `"updates"`: **노드가 반환한 변경분만** `{노드이름: 반환값}` 형태로 나옵니다. 기본값이 이 모드입니다.
- `"messages"`: LLM이 생성하는 **토큰 단위 출력**입니다. 챗봇의 타이핑 효과에 씁니다.
- `"debug"`: 실행 과정의 상세 이벤트입니다.

참고로 `invoke`의 최종 결과는 `stream_mode="values"`의 마지막 chunk와 같습니다. 그래서 중간 과정이 필요 없으면 `invoke`가 더 간단하고, 노드가 여러 개이거나 LLM 호출이 길어서 사용자에게 진행 상황을 보여줘야 하면 `stream`이 적합합니다. 비동기 환경에서는 각각 `ainvoke`, `astream`을 쓰면 됩니다.

---


`agent.invoke`와 `graph.invoke`는 같은 메서드라서, 쓸 수 있는 인자가 완전히 같습니다. `create_agent()`가 반환하는 것도 `CompiledStateGraph`이고, 둘 다 `Pregel.invoke`를 그대로 씁니다. 다른 점은 입력(`input`)에 어떤 State를 넣느냐뿐입니다.

아래는 이 PC에 설치된 langgraph 1.2.14 / langchain 1.4.4의 실제 시그니처와 docstring에서 확인한 내용입니다. 패키지는 옆 폴더의 `LangGraph/.venv`에 있었습니다.

## 시그니처
```python
invoke(
    input,                      # 필수: State 입력 또는 Command
    config=None,                # RunnableConfig
    *,
    context=None,
    stream_mode="values",
    print_mode=(),
    output_keys=None,
    interrupt_before=None,
    interrupt_after=None,
    durability=None,
    control=None,
    version="v1",
    **kwargs,
)
```

## 인자별 설명

| 인자 | 설명 | 예시 |
|---|---|---|
| `input` | 그래프 State 입력(dict), `Command`, 또는 `None` | `{"messages": [...]}`, `Command(resume=...)` |
| `config` | 실행 설정 (아래 표 참고) | `{"configurable": {"thread_id": "1"}}` |
| `context` | 실행 중에 바뀌지 않는 정적 컨텍스트. 도구나 노드에서 `runtime.context`로 꺼내 씁니다. `context_schema` 타입에 맞춰 넣습니다. | `context=Context(user_id="u1")` |
| `stream_mode` | 반환 형식. 기본값 `"values"`는 최종 State를 반환하고, 다른 값이면 청크 리스트를 반환합니다. | `"values"`, `"updates"`, `"messages"`, `"custom"`, `"checkpoints"`, `"tasks"`, `"debug"` |
| `print_mode` | `stream_mode`와 같은 값을 받지만 콘솔에 출력만 합니다. 디버깅용이고 반환값에는 영향이 없습니다. | `print_mode="updates"` |
| `output_keys` | 반환받을 State 키를 지정합니다. | `output_keys=["summary"]` |
| `interrupt_before` | 지정한 노드를 실행하기 직전에 멈춥니다. 정적 브레이크포인트이고 체크포인터가 필요합니다. | `["tools"]`, `"*"` |
| `interrupt_after` | 지정한 노드를 실행한 직후에 멈춥니다. | `["agent"]` |
| `durability` | 체크포인트 저장 시점 | `"sync"`: 다음 단계 전에 저장, `"async"`(기본): 다음 단계와 병렬로 저장, `"exit"`: 종료 시에만 저장 |
| `control` | 실행을 협조적으로 멈추게(drain) 요청하는 제어 객체. 고급 기능이라 일반적으로는 쓰지 않습니다. | |
| `version` | 스트리밍 출력 형식. `"v2"`는 `stream_mode`가 `"values"`가 아닐 때 `StreamPart` 타입 dict를 반환합니다. | `"v1"`(기본), `"v2"` |

## `config`(RunnableConfig)에 넣을 수 있는 키

| 키 | 설명 |
|---|---|
| `configurable` | `thread_id`(대화 구분), `checkpoint_id`(특정 시점부터 다시 실행), 사용자 정의 값 |
| `recursion_limit` | 최대 실행 단계 수. 기본값은 25이고, 넘으면 `GraphRecursionError`가 납니다. |
| `tags`, `metadata` | LangSmith 추적용 태그와 메타데이터 |
| `callbacks` | 콜백 핸들러 |
| `run_name`, `run_id` | 실행 이름과 ID |
| `max_concurrency` | 병렬로 실행할 노드의 최대 개수 |

## 입력(`input`)의 차이

| | `agent.invoke` (create_agent) | `graph.invoke` (직접 만든 StateGraph) |
|---|---|---|
| State | `AgentState`: `messages`가 핵심이고, `state_schema`로 확장할 수 있습니다. | 직접 정의한 State. 예: ex01_01의 `task`, `messages`, `summary` |
| 입력 예 | `{"messages": [{"role": "user", "content": "..."}]}` | `{"task": "hello.txt 작성..."}` |
| 결과 | `result["messages"]`, 응답 형식을 지정했다면 `result["structured_response"]` | 정의한 State 전체 |

## 종합 예시
```python
result = agent.invoke(
    {"messages": [{"role": "user", "content": "안녕"}]},
    config={
        "configurable": {"thread_id": "t1"},
        "recursion_limit": 50,
        "tags": ["study"],
    },
    context=Context(user_id="user_123"),
    durability="sync",
    print_mode="updates",   # 진행 과정을 콘솔에 출력
)
```

**참고:** 중간 과정을 실시간으로 받으려면 `invoke` 대신 `stream`을 쓰세요. `stream`은 위 인자에 더해 `subgraphs=True`(서브그래프 이벤트 포함)와 `debug`도 받습니다. 비동기 버전은 `ainvoke`와 `astream`입니다.