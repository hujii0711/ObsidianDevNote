아래는 문서나 학습 노트에 바로 저장할 수 있도록 정리한 마크다운입니다.

# LangChain `create_tool_calling_agent`와 `create_agent`의 차이

LangChain의 `create_tool_calling_agent`와 `create_agent`는 모두 LLM이 Tool을 호출하는 Agent를 생성한다는 공통점이 있지만, 추상화 수준과 Agent 구성 및 실행 방식에 차이가 있다.

핵심적인 차이는 다음과 같다.

- `create_tool_calling_agent`: 기존 LangChain의 Agent 구성 방식으로, Prompt, LLM, Tool을 직접 조합하여 Agent를 생성한다.
- `create_agent`: LangChain 1.x에서 권장하는 표준 Agent 생성 API로, LangGraph 기반 실행 구조를 사용하며 Agent의 실행 루프와 상태 관리를 통합한다.

## 1. 두 API 비교

| 구분      | create_tool_calling_agent | create_agent      |
| ------- | ------------------------- | ----------------- |
| 도입 배경   | 기존 Agent API              | 새로운 표준 Agent API  |
| 추상화 수준  | 상대적으로 낮음                  | 높음                |
| 기반 구조   | Runnable 기반               | LangGraph 기반      |
| 프롬프트    | `ChatPromptTemplate` 필요   | 기본적으로 별도 프롬프트 불필요 |
| Tool 등록 | 직접 구성                     | `tools` 인자로 전달    |
| 실행 루프   | `AgentExecutor` 필요        | 내부에서 관리           |
| 상태 관리   | 직접 구성                     | LangGraph 상태 관리   |
| 체크포인터   | 별도 구성                     | 통합 지원             |
| 추천 용도   | 기존 코드 및 세밀한 구성            | 신규 프로젝트           |

## 2. create_tool_calling_agent 사용 방법

기존 방식은 Agent를 구성하는 여러 요소를 직접 조합해야 한다.

### 예제 코드

```
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def add(a: int, b: int) -> int:
    """두 숫자를 더합니다."""
    return a + b


llm = ChatOpenAI(model="gpt-4o-mini")

tools = [add]

prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 유용한 AI 에이전트입니다."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(
    llm,
    tools,
    prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

result = agent_executor.invoke({
    "input": "10과 20을 더해줘"
})

print(result["output"])
```

### 실행 구조

```
사용자 입력
    ↓
AgentExecutor
    ↓
create_tool_calling_agent
    ↓
LLM
    ↓
Tool 호출 여부 판단
    ↓
Tool 실행
    ↓
실행 결과를 LLM에 전달
    ↓
최종 답변
```

여기서 중요한 점은 `create_tool_calling_agent()` 자체가 전체 실행을 담당하는 것이 아니라는 것이다.

`AgentExecutor`가 Agent의 실행 루프를 담당한다.

## 3. create_agent 사용 방법

LangChain 1.x에서 권장하는 방식이다.

### 예제 코드

```
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI


@tool
def add(a: int, b: int) -> int:
    """두 숫자를 더합니다."""
    return a + b


llm = ChatOpenAI(model="gpt-4o-mini")

agent = create_agent(
    model=llm,
    tools=[add],
    system_prompt="당신은 유용한 AI 에이전트입니다."
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "10과 20을 더해줘"}
    ]
})

print(result["messages"][-1].content)
```

### 실행 구조

```
사용자 입력
    ↓
create_agent로 생성된 Agent Graph
    ↓
LLM 호출 (Model Node)
    ↓
Tool 호출 여부 판단
    ↓
Tool 호출이 있으면
    ↓
Tool Node 실행
    ↓
실행 결과를 메시지에 추가
    ↓
LLM 재호출
    ↓
Tool 호출이 없으면 종료
    ↓
최종 답변
```

`create_agent()`는 단순히 LLM과 Tool을 연결하는 것이 아니라 LangGraph 기반의 실행 그래프를 생성한다.

### 주요 확장 기능

| 기능                | 설명                |
| ----------------- | ----------------- |
| `checkpointer`    | 대화 상태 및 실행 상태 저장  |
| `middleware`      | 모델 호출 전후의 동작 제어   |
| `state_schema`    | 사용자 정의 상태 관리      |
| `response_format` | 구조화된 응답 생성        |
| `context`         | 실행 시점에 필요한 의존성 전달 |

## 4. 가장 중요한 차이: 실행 엔진

두 API의 차이를 이해하려면 실행 엔진을 살펴보는 것이 좋다.

### 4.1 기존 방식: create_tool_calling_agent

```
AgentExecutor
    │
    │ 실행 루프 관리
    ▼
Agent
    │
    │ LLM + Tool 호출 판단
    ▼
Tool
```

기존 방식에서는 `AgentExecutor`가 Agent의 실행 루프를 관리한다.

### 4.2 새로운 방식: create_agent

```
LangGraph StateGraph
    │
    ▼
Model Node
    │
    ▼
Tool Node
    │
    ▼
Model Node
    │
    └──── Tool 호출이 끝날 때까지 순환
```

새로운 방식에서는 LangGraph의 상태(State), 노드(Node), 엣지(Edge)를 이용하여 Agent의 실행 흐름을 관리한다.

즉, 기존 방식은 `AgentExecutor` 중심이고 새로운 방식은 LangGraph의 그래프 실행 구조 중심이다.

## 5. LangChain 버전에 따른 변화

LangChain 1.0부터 Agent API가 정리되면서 기존 기능 상당수가 `langchain-classic`으로 이동했다.

| 구분                 | LangChain 0.x               | LangChain 1.x            |
| ------------------ | --------------------------- | ------------------------ |
| 권장 Agent 생성        | 여러 Agent 생성 함수              | `create_agent`           |
| Tool Calling Agent | `create_tool_calling_agent` | `langchain_classic`에서 제공 |
| 실행 관리              | `AgentExecutor`             | LangGraph                |
| 확장 방식              | Runnable 및 Executor         | Middleware 및 Graph       |

### Import 방식

```
# 최신 권장 방식
from langchain.agents import create_agent

# 기존 방식 (LangChain Classic)
from langchain_classic.agents import (
    create_tool_calling_agent,
    AgentExecutor
)
```

따라서 신규 LangChain 1.x 프로젝트에서는 `create_agent`를 사용하는 것이 좋다.

## 6. 어떤 것을 사용하는 것이 좋을까?

LangGraph 기반으로 Agent를 개발한다면 다음과 같이 구분할 수 있다.

| 개발 목적                             | 추천 API                      |
| --------------------------------- | --------------------------- |
| 신규 Agent 개발                       | `create_agent`              |
| 체크포인터를 이용한 대화 상태 관리               | `create_agent`              |
| Middleware를 이용한 동적 프롬프트 및 Tool 제어 | `create_agent`              |
| 기존 AgentExecutor 기반 프로젝트 유지보수     | `create_tool_calling_agent` |

## 7. 결론

`create_tool_calling_agent`가 LLM의 Tool Calling 기능을 활용하기 위한 기존 Agent 생성 방식이라면, `create_agent`는 이를 포함하여 상태 관리와 실행 흐름까지 통합한 LangGraph 기반의 새로운 Agent 생성 방식이다.

핵심적으로 다음과 같이 이해하면 된다.

- `create_tool_calling_agent`: Agent 생성과 실행 관리를 분리하여 구성하는 기존 방식
- `create_agent`: LangGraph 기반으로 Agent 생성과 실행 흐름을 통합한 새로운 방식

**신규 프로젝트에서는 `create_agent`를 우선적으로 사용하는 것을 권장한다.**

버전별 API 차이를 명확히 정리해줘두 예제의 입력과 출력 형식을 통일해줘
