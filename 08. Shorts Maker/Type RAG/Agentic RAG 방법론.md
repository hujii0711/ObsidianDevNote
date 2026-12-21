# **Agentic RAG에서 AI Agent가 검색 과정과 실행 단계를 스스로 결정하도록 만드는 방법**

Agentic RAG의 핵심은 단순히 LLM에 검색 기능을 연결하는 것이 아니다.

**LLM이 현재 상황을 판단하고, 다음에 수행할 작업을 선택할 수 있도록 실행 환경과 제어 구조를 설계하는 것**이다.

이를 위해서는 크게 5가지 장치가 필요하다.
1. **Tool Calling**: Agent가 사용할 수 있는 도구 제공
2. **System Prompt**: Agent의 역할과 판단 기준 정의
3. **Agent Loop (ReAct)**: 실행 결과를 관찰하고 다음 행동 결정
4. **State 관리**: 이전 검색 결과와 실행 이력 유지
5. **Conditional Routing**: 판단 결과에 따라 실행 경로 분기

LangGraph에서는 이 요소들을 조합하여 Agentic RAG를 구현할 수 있다.

## **1. 전체 아키텍처**

일반적인 RAG와 Agentic RAG의 차이를 먼저 살펴보자.

### **일반적인 Naive RAG**

```
사용자 질문
    |
    v
Retriever
    |
    v
검색 결과
    |
    v
LLM
    |
    v
최종 답변
```

검색과 답변 생성 순서가 고정되어 있다.

### **Agentic RAG**

```
                사용자 질문
                    |
                    v
                AI Agent
                    |
                    v
              다음 행동 결정
                    |
          +---------+---------+
          |         |         |
          v         v         v
       검색 실행  질문 분석   최종 답변
          |
          v
       검색 결과
          |
          v
       Observation
          |
          +---------> AI Agent
                       |
                       v
                   다음 행동 결정
```

Agent는 검색 결과를 받은 다음 다시 판단한다.

예를 들어 검색 결과가 부족하면 검색어를 변경하고, 다른 검색 도구를 사용하거나 추가 검색을 실행한다.

이러한 다단계 실행 및 반복 구조가 Agentic RAG의 핵심이다.

Microsoft Learn+1

## **2. 장치 ① Tool Calling**

가장 기본적인 장치)
Agent가 스스로 행동하려면 우선 행동할 수 있는 도구가 제공되어야 한다.
예를 들어 RAG 시스템에서는 다음과 같은 도구를 제공할 수 있다.

|Tool|역할|
|---|---|
|`search_documents`|사내 문서 검색|
|`search_web`|외부 웹 검색|
|`search_database`|데이터베이스 검색|
|`rewrite_query`|검색어 재작성|
|`get_document_detail`|특정 문서 상세 조회|

중요한 점은 도구를 제공하되, 어떤 도구를 언제 사용할지는 LLM이 판단하도록 만드는 것이다.

### **Python 예제**
```python
from langchain.tools import tool


@tool
def search_documents(query: str):
    """사내 기술 문서에서 관련 내용을 검색한다."""
    return retriever.invoke(query)


@tool
def search_web(query: str):
    """외부 웹에서 최신 정보를 검색한다."""
    return web_search.invoke(query)


@tool
def search_database(query: str):
    """업무 데이터베이스에서 정보를 조회한다."""
    return database_search(query)
```

이렇게 만든 Tool들을 Agent에 전달한다.
```python
tools = [
    search_documents,
    search_web,
    search_database
]
```

그러면 LLM은 사용자 질문과 현재 상황에 따라 적절한 Tool을 선택할 수 있다.

예를 들어 다음과 같다.

|사용자 질문|Agent의 Tool 선택|
|---|---|
|사내 개발 표준은?|`search_documents`|
|최신 LangGraph API는?|`search_web`|
|특정 프로젝트의 작업 건수는?|`search_database`|
|사내 기술 표준과 최신 API 차이는?|여러 Tool 조합|

여기서 Tool의 이름과 설명은 매우 중요하다. LLM은 Tool의 설명을 참고하여 어떤 도구를 호출할지 판단하기 때문이다.

Microsoft Learn+1

## **3. 장치 ② System Prompt**

Tool을 제공했다고 해서 Agent가 반드시 적절한 판단을 하는 것은 아니다.
LLM에게 어떤 상황에서 어떤 행동을 선택해야 하는지 판단 기준을 제공해야 한다.
이를 담당하는 것이 System Prompt다.

### **System Prompt 예제**
```python
SYSTEM_PROMPT = """
당신은 사내 기술 문서 검색 전문 AI Agent입니다.

다음 원칙에 따라 작업을 수행하세요.

[작업 원칙]

1. 질문에 답변하기 위해 사내 문서 검색이 필요한지 판단하세요.

2. 사내 기술 문서에 관한 질문은
   search_documents 도구를 사용하세요.

3. 최신 기술 정보가 필요한 경우
   search_web 도구를 사용하세요.

4. 검색 결과가 부족하거나 질문의 일부만 해결했다면
   검색어를 변경하여 추가 검색하세요.

5. 여러 정보가 필요한 질문은
   하위 질문으로 분리하여 각각 검색하세요.

6. 충분한 근거가 확보되었다면
   더 이상 검색하지 말고 최종 답변을 작성하세요.

7. 검색 결과에 근거가 없는 내용은
   임의로 추측하지 마세요.
"""
```

이렇게 하면 Agent가 다음과 같은 판단을 수행할 수 있다.

```
사용자 질문:
LangGraph의 Checkpointer와
MemorySaver의 차이를 설명해줘.

Agent 판단:
두 개념에 대한 정보가 필요하다.

실행:
search_documents(
    "LangGraph Checkpointer"
)

검색 결과:
Checkpointer 개념은 확보했지만
MemorySaver 설명이 부족하다.

Agent 판단:
추가 검색이 필요하다.

실행:
search_documents(
    "LangGraph MemorySaver"
)

검색 결과:
두 개념의 정보를 확보했다.

Agent 판단:
추가 검색 불필요.

최종 답변 생성
```

여기서 중요한 점은 System Prompt가 모든 실행 순서를 고정하는 것이 아니라, **LLM이 판단할 수 있도록 행동 원칙과 제약 조건을 정의한다는 것**이다.

## **4. 장치 ③ Agent Loop (ReAct 패턴)**

Agentic RAG의 핵심)
Agent가 검색을 반복하고 다음 행동을 결정하도록 만드는 핵심 구조다.
대표적으로 ReAct(Reasoning + Acting) 패턴을 활용할 수 있다.

ReAct는 다음 과정을 반복한다.
- Reasoning: 현재 상황을 판단한다.
- Action: 적절한 도구를 선택하고 실행한다.
- Observation: 도구 실행 결과를 관찰한다.

### **ReAct 처리 과정**
```
       사용자 질문
            |
            v
         Reasoning
       (상황 판단)
            |
            v
          Action
       (도구 선택)
            |
            v
          Tool
        (검색 실행)
            |
            v
       Observation
        (결과 관찰)
            |
            v
         Reasoning
            |
       +----+----+
       |         |
       v         v
    추가 검색   최종 답변
       |
       +----> Action
```

### **실제 동작 예시**

질문:

> LangGraph에서 Checkpointer의 역할과 사용 방법을 설명하고, MemorySaver와 비교해줘.

|단계|Agent 판단 및 실행|
|---|---|
|Reasoning 1|Checkpointer와 MemorySaver 정보가 필요함|
|Action 1|`search_documents("Checkpointer")`|
|Observation 1|Checkpointer의 상태 저장 기능 확인|
|Reasoning 2|MemorySaver의 구체적인 설명이 부족함|
|Action 2|`search_documents("MemorySaver")`|
|Observation 2|MemorySaver 구현 정보 확인|
|Reasoning 3|두 개념의 비교에 필요한 정보 확보|
|Final|두 개념의 역할과 차이 설명|

이러한 반복 구조가 있어야 검색 결과를 바탕으로 다음 행동을 결정할 수 있다.

### **LangGraph에서 구현하는 방법**

LangGraph에서는 `StateGraph`, `ToolNode`, `tools_condition` 등을 활용할 수 있다.

```python
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import MessagesState

from langchain.chat_models import init_chat_model


# LLM 설정
llm = init_chat_model(
    "모델명",
    temperature=0
)

# Agent에 Tool 연결
llm_with_tools = llm.bind_tools(tools)


# Agent Node
def agent(state: MessagesState):

    response = llm_with_tools.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            *state["messages"]
        ]
    )

    return {
        "messages": [response]
    }


# Graph 구성
builder = StateGraph(MessagesState)

builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")

graph = builder.compile()
```

실행:

```python
result = graph.invoke({
    "messages": [
        {
            "role": "user",
            "content": "LangGraph Checkpointer의 역할은?"
        }
    ]
})
```

### **코드에서 중요한 부분**

```python
builder.add_conditional_edges(
    "agent",
    tools_condition
)
```

Agent의 응답에 Tool 호출 요청이 있는지 확인하여 실행 경로를 결정한다.

- Tool 호출이 있으면 `tools` Node로 이동한다.
- Tool 호출이 없으면 최종 답변으로 판단하고 종료한다.

```
builder.add_edge("tools", "agent")
```

Tool 실행 결과를 다시 Agent에 전달한다.
이 연결이 바로 Agent의 반복적인 의사결정 구조를 만든다.
즉, LangGraph에서 Agentic RAG를 구현할 때 핵심은 **Agent → Tool → Agent의 순환 구조**다.

## **5. 장치 ④ State 관리**

Agent가 여러 번 검색하려면 이전 검색 결과와 실행 이력을 유지해야 한다.
이를 위해 LangGraph에서는 State를 사용한다.
예를 들어 다음과 같은 State를 구성할 수 있다.

```python
from typing import TypedDict

class AgentState(TypedDict):

    question: str

    search_queries: list[str]

    retrieved_documents: list[str]

    observations: list[str]

    iteration_count: int

    final_answer: str
```

각 필드의 역할은 다음과 같다.

|State|역할|
|---|---|
|`question`|최초 사용자 질문|
|`search_queries`|지금까지 실행한 검색어|
|`retrieved_documents`|검색된 문서 목록|
|`observations`|검색 결과에 대한 평가 및 관찰|
|`iteration_count`|검색 반복 횟수|
|`final_answer`|최종 답변|

### **State를 활용하는 이유**

예를 들어 다음과 같은 상황을 생각해보자.
```
최초 질문:
LangGraph의 Checkpointer는 무엇인가?

검색 1:
"LangGraph Checkpointer"

검색 결과:
상태 저장 및 복구 기능 확인

추가 질문:
Checkpointer를 이용한 대화 기록 유지 방법은?

검색 2:
"LangGraph Checkpointer thread_id"

검색 결과:
thread_id를 이용한 상태 관리 확인
```

두 번째 검색을 수행할 때 첫 번째 검색 결과를 잃어버리면 안 된다.
State에 검색 결과를 누적하면 이전 검색 결과를 참고하면서 추가 검색을 수행할 수 있다.
또한 LangGraph의 Checkpointer를 함께 사용하면 실행 단계 간 State를 저장하고 대화 세션을 유지할 수 있다.

## **6. 장치 ⑤ Conditional Routing**

Agent가 판단한 결과에 따라 다음 실행 경로를 선택하는 장치다.
앞서 설명한 ReAct에서는 Tool 호출 여부를 기준으로 분기했다.
하지만 실제 Agentic RAG에서는 더 다양한 분기 조건을 사용할 수 있다.
예를 들어 다음과 같다.

```
              Agent
                |
                v
           결과 평가
                |
       +--------+--------+
       |        |        |
       v        v        v
    충분함   부족함   주제 불일치
       |        |        |
       v        v        v
    Generate  Rewrite  다른 Tool
       |        |        |
       v        v        v
      END    Retrieve  Retrieve
```

LangGraph 구현 예제:
```python
def route_after_evaluation(state):

    if state["iteration_count"] >= 3:
        return "generate"

    if state["relevance"] == "relevant":
        return "generate"

    if state["relevance"] == "insufficient":
        return "rewrite"

    return "alternative_search"
```

```python
builder.add_conditional_edges(
    "evaluate",
    route_after_evaluation,
    {
        "generate": "generate",
        "rewrite": "rewrite",
        "alternative_search": "alternative_search"
    }
)
```

이렇게 하면 Agent가 검색 결과를 평가한 뒤 다음 행동을 결정하는 구조를 만들 수 있다.

## **7. 추가로 필요한 실행 제어 장치**

Agent에게 자율적인 판단을 허용하더라도 무제한으로 실행하도록 만들면 안 된다.
실제 서비스에서는 다음과 같은 제어 장치가 필요하다.

|제어 장치|목적|구현 방법|
|---|---|---|
|최대 반복 횟수|무한 검색 방지|`iteration_count`|
|최대 Tool 호출 수|불필요한 도구 실행 방지|Tool 호출 카운터|
|Timeout|장시간 실행 방지|실행 시간 제한|
|검색 결과 평가|불필요한 반복 검색 방지|Grader|
|종료 조건|충분한 정보 확보 시 종료|Conditional Edge|
|Fallback|검색 실패 시 대체 처리|기본 RAG 또는 답변 보류|

예를 들어 최대 3회까지만 검색하도록 제한할 수 있다.

```python
MAX_ITERATIONS = 3

def should_continue(state):

    if state["iteration_count"] >= MAX_ITERATIONS:
        return "generate"

    if state["is_sufficient"]:
        return "generate"

    return "continue"
```

Microsoft의 Agentic RAG 설계 가이드에서도 반복 제한, Timeout, Fallback, Tool 선택 정확도 및 요청별 비용 측정을 중요한 설계 요소로 제시한다.

Microsoft Learn+1

## **8. 전체적으로 어떤 장치들이 필요한가?**

지금까지 설명한 내용을 정리하면 다음과 같다.

|장치|담당 역할|핵심 기술|
|---|---|---|
|Tool Calling|Agent의 실행 수단 제공|`bind_tools()`|
|System Prompt|판단 기준 및 행동 원칙 제공|System Message|
|Agent Loop|반복적인 판단 및 실행|ReAct|
|State|검색 결과와 실행 이력 유지|`TypedDict`, `MessagesState`|
|Conditional Routing|판단에 따른 실행 경로 결정|`add_conditional_edges()`|
|Checkpointer|실행 상태 저장 및 복구|`MemorySaver` 등|
|Guardrails|반복 및 실행 범위 제한|Counter, Timeout|

## **9. 추천하는 Agentic RAG 구현 아키텍처**

실제 LangGraph 프로젝트에서는 다음 구조로 구현하는 것을 추천한다.

```
                    START
                      |
                      v
                Query Analysis
                 (질문 분석)
                      |
                      v
                    Agent
                (행동 결정)
                      |
             +--------+--------+
             |                 |
             v                 v
         Tool Calling       Final Answer
             |                 |
             v                 v
        Tool Execution         END
             |
             v
         Observation
        (검색 결과 관찰)
             |
             v
        Result Evaluation
         (결과 적절성)
             |
       +-----+------+
       |            |
       v            v
    부족함         충분함
       |            |
       v            v
     Agent       Generate
       |            |
       +            v
       |           END
       +---- 반복
```

실제 구현에서는 `Agent`가 직접 Tool 호출을 결정하는 ReAct 방식과, 별도의 `Result Evaluation` Node가 검색 결과를 평가하는 방식을 결합할 수 있다.

이렇게 하면 Agent의 자율적인 검색과 Corrective RAG의 검색 품질 평가를 함께 활용할 수 있다.

## **10. 핵심 이해: 누가 무엇을 결정하는가?**

Agentic RAG를 이해할 때 가장 중요한 부분이다.

|구분|일반 RAG|Agentic RAG|
|---|---|---|
|검색 실행 여부|사전에 결정|Agent가 결정|
|검색 도구|고정된 Retriever|여러 Tool 중 선택|
|검색 횟수|일반적으로 1회|필요에 따라 반복|
|검색어|사용자 질문 기반|Agent가 재작성 가능|
|검색 결과 처리|바로 LLM 전달|결과 관찰 후 추가 행동 결정|
|실행 흐름|고정 파이프라인|조건부 및 반복 실행|

**결론적으로 Agentic RAG는 LLM에 다음 세 가지 권한을 부여하는 구조라고 이해하면 된다.**
1. **선택권:** 어떤 검색 도구를 사용할 것인가?
2. **실행권:** 어떤 작업을 어떤 순서로 실행할 것인가?
3. **판단권:** 검색 결과가 충분한가? 추가 검색이 필요한가?

다만 이 권한은 무제한이 아니라 개발자가 제공한 Tool, Prompt, State, Graph의 실행 제약 안에서 작동한다.

### **추천 학습 순서**

현재 LangGraph를 학습하면서 Agentic RAG를 직접 구현하려는 목적이라면 다음 순서가 좋다.
1. `bind_tools()`를 이용한 Tool Calling 구현
2. `Agent → Tool → Agent` ReAct 반복 구조 구현
3. State에 검색 결과 및 Observation 누적
4. LLM Grader를 통한 검색 결과 평가
5. Conditional Edge를 이용한 추가 검색 및 종료 처리
6. Checkpointer를 이용한 대화 상태 유지

이 과정을 이해하면 단순히 검색 도구를 사용하는 Agent를 넘어, **검색 결과에 따라 스스로 다음 작업을 결정하는 Agentic RAG 시스템**을 구현할 수 있다.