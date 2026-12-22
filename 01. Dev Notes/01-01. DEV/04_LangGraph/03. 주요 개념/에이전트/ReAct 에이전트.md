
**ReAct 에이전트(Reasoning + Acting Agent)**는 LLM이 단순히 답변을 생성하는 데 그치지 않고, **생각(Reasoning) → 행동(Acting) → 관찰(Observation)**을 반복하면서 문제를 해결하는 AI 에이전트 구조이다.

쉽게 말하면 AI가 문제를 해결하기 위해 스스로 다음 행동을 판단하고, 필요한 도구를 호출하고, 결과를 확인한 다음 다시 판단하는 방식이다.

## 1. ReAct의 핵심 개념

ReAct는 세 가지 과정을 반복한다.

|구성 요소|설명|
|---|---|
|Reasoning|현재 상황을 분석하고 다음 행동을 결정|
|Acting|외부 도구(API, 검색, DB 등)를 실행|
|Observation|도구 실행 결과를 확인하고 다음 판단에 반영|

### 동작 예시

사용자 질문:

> 오늘 서울 날씨를 확인하고 비가 오면 우산을 챙겨야 하는지 알려줘.

ReAct 에이전트의 동작 과정은 다음과 같다.

1. **Reasoning (생각)**
    - 서울의 현재 날씨를 확인해야겠다고 판단한다.
2. **Acting (행동)**
    - 날씨 API를 호출한다.
3. **Observation (관찰)**
    - API 결과: 서울 강수 확률 80%
4. **Reasoning (재판단)**
    - 비가 올 가능성이 높으므로 우산을 챙기라고 안내해야겠다고 판단한다.
5. **Final Answer (최종 답변)**
    - 오늘 서울은 강수 확률이 80%이므로 우산을 챙기는 것이 좋습니다.

이처럼 필요한 작업이 끝날 때까지 Reasoning과 Acting을 반복한다.

## 2. ReAct 동작 구조

일반적인 ReAct 에이전트 구조를 코드 관점에서 표현하면 다음과 같다.

```python
# ReAct Agent의 개념적인 동작 구조

while True:
    # 1. Reasoning
    decision = llm.invoke(
        user_question,
        tools=available_tools
    )

    # 2. Acting
    if decision.tool_call:
        result = execute_tool(
            decision.tool_name,
            decision.arguments
        )

        # 3. Observation
        user_question += f"\n도구 실행 결과: {result}"

    else:
        # 최종 답변
        return decision.final_answer
```

실제 LangGraph 구현에서는 모델의 Tool Call과 ToolNode 등을 이용해 이러한 흐름을 구성할 수 있다.

## 3. ReAct와 일반 LLM의 차이

|구분|일반 LLM|ReAct Agent|
|---|---|---|
|응답 방식|학습된 지식으로 답변|추론과 도구 실행을 결합|
|외부 API|기본적으로 직접 호출하지 않음|필요에 따라 호출|
|DB 조회|직접 수행하지 못함|DB 도구를 통해 조회|
|검색|별도 기능 필요|검색 도구 활용|
|반복 작업|기본적으로 제한적|결과에 따라 반복 실행|
|자율성|상대적으로 낮음|상대적으로 높음|

## 4. LangGraph에서 ReAct 구현

LangGraph의 `create_agent`는 ReAct 방식의 에이전트를 구현하는 대표적인 방법이다.

### 구현 예제

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.chat_models import init_chat_model

# 1. 도구 정의
@tool
def search_database(keyword: str) -> str:
    """데이터베이스에서 키워드로 검색한다."""
    return f"{keyword} 검색 결과"

@tool
def calculate(expression: str) -> str:
    """수식을 계산한다."""
    return str(eval(expression))

# 2. LLM 생성
model = init_chat_model("모델명")

# 3. ReAct Agent 생성
agent = create_agent(
    model=model,
    tools=[search_database, calculate],
    system_prompt="필요한 도구를 활용하여 문제를 해결하세요."
)

# 4. 실행
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "매출 데이터를 검색하고 계산해줘."
        }
    ]
})

print(result["messages"][-1].content)
```

> 위 코드는 개념을 보여주기 위한 예제다. 실제 운영 환경에서는 `eval()` 대신 안전한 계산 로직을 사용해야 한다.

## 5. ReAct와 다른 에이전트 패턴 비교

|에이전트 패턴|핵심 특징|
|---|---|
|ReAct|생각하고 도구를 실행하는 과정을 반복|
|Plan-and-Execute|먼저 전체 계획을 수립하고 단계별 실행|
|Reflection|실행 결과를 스스로 평가하고 개선|
|Multi-Agent|여러 에이전트가 역할을 분담하여 협업|

### 각 패턴의 특징
- **ReAct**: 하나의 에이전트가 상황에 따라 다음 행동을 결정하는 방식
- **Plan-and-Execute**: 복잡한 작업을 여러 단계로 나누어 계획하고 실행하는 방식
- **Reflection**: 실행 결과를 평가하고 오류나 부족한 부분을 개선하는 방식
- **Multi-Agent**: 여러 에이전트가 서로 다른 역할을 담당하면서 협업하는 방식

## 6. 핵심 정리

**ReAct = Reasoning + Acting**

|단계|역할|
|---|---|
|Reasoning|무엇을 해야 할지 생각한다.|
|Acting|필요한 도구를 실행한다.|
|Observation|실행 결과를 확인한다.|
|반복|결과에 따라 다시 생각하고 행동한다.|

결국 ReAct는 단순한 LLM 챗봇을 외부 시스템과 상호작용하면서 실제 업무를 수행할 수 있는 에이전트로 확장하는 대표적인 설계 패턴이다.

### LangGraph 학습 연결 과정

```
ReAct Agent
    ↓
Tool Calling
    ↓
ToolNode
    ↓
StateGraph
    ↓
create_agent
```

이 흐름을 이해하면 LangGraph 에이전트의 내부 동작 원리를 상당 부분 이해할 수 있다.