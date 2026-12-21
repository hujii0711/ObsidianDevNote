# **Adaptive RAG에서 질문 복잡도에 따라 검색 및 처리 전략을 선택하는 방법**

Adaptive RAG의 핵심은 **사용자 질문을 분석하여 질문에 적합한 RAG 실행 전략을 선택하도록 만드는 것**이다.
일반적인 Naive RAG는 모든 질문에 동일한 검색 과정을 적용한다.
반면 Adaptive RAG는 질문의 복잡도와 특성을 분석하여 다음과 같이 처리 방식을 변경한다.

- 단순 질문: LLM이 직접 답변
- 일반적인 지식 질문: 단일 검색 후 답변
- 복잡한 질문: 여러 문서를 검색하거나 반복 검색
- 최신 정보가 필요한 질문: 외부 웹 검색
- 검색 결과가 부족한 질문: Corrective RAG 방식으로 보정

이를 위해서는 크게 4가지 장치가 필요하다.
1. **Query Classification**: 질문의 유형과 복잡도 분류
2. **Strategy Routing**: 분류 결과에 따라 처리 전략 선택
3. **Strategy Execution**: 선택된 RAG 전략 실행
4. **Result Evaluation**: 답변의 충분성을 평가하고 필요하면 추가 처리

## **1. 전체 아키텍처**

일반적인 Adaptive RAG는 다음과 같은 구조로 구현할 수 있다.
```
                  사용자 질문
                      |
                      v
               Query Classifier
                (질문 분석)
                      |
                      v
               Strategy Router
                (전략 선택)
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Direct       Naive       Agentic
       Answer        RAG          RAG
          |           |           |
          v           v           v
       LLM 생성    문서 검색    반복 검색
          |           |           |
          |           v           v
          |         LLM 생성    결과 평가
          |           |           |
          |           |           v
          |           |       추가 검색
          |           |           |
          +-----------+-----------+
                      |
                      v
                 최종 답변
```

여기서 가장 중요한 부분은 `Query Classifier`와 `Strategy Router`다.

Query Classifier가 질문의 특성을 분석하고, Strategy Router가 그 결과에 따라 적절한 실행 경로를 선택한다.

## **2. 장치 ① Query Classification**

가장 핵심적인 장치)
Query Classification은 사용자 질문의 유형이나 복잡도를 분석하는 과정이다.
이 단계에서 질문을 어떤 전략으로 처리해야 하는지 결정하는 데 필요한 정보를 추출한다.

### **2.1 질문 분류 기준**

예를 들어 다음과 같은 기준을 사용할 수 있다.

| 분류             | 질문 특성            | 처리 전략          |
| -------------- | ---------------- | -------------- |
| Simple         | 일반적인 개념 설명       | Direct Answer  |
| Single-hop     | 하나의 문서에서 답변 가능   | Naive RAG      |
| Multi-hop      | 여러 문서의 정보 조합 필요  | Multi-step RAG |
| Complex        | 계획 수립 및 반복 검색 필요 | Agentic RAG    |
| Time-sensitive | 최신 정보 필요         | Web Search     |

여기서 Single-hop과 Multi-hop의 차이를 이해하는 것이 중요하다.

**Single-hop 질문**)
하나의 문서 또는 하나의 검색 결과에서 답변할 수 있는 질문이다.
```
질문:
LangGraph Checkpointer란 무엇인가?

검색:
"LangGraph Checkpointer"

답변:
하나의 문서에서 필요한 정보 확보
```

**Multi-hop 질문**)
여러 문서에서 정보를 가져와 조합해야 답변할 수 있는 질문이다.
```
질문:
LangGraph Checkpointer와 MemorySaver의 차이,
그리고 대화 기록 유지 방법을 설명해줘.

검색 1:
Checkpointer 개념

검색 2:
MemorySaver 구현 방식

검색 3:
thread_id를 이용한 상태 유지 방식

답변:
세 가지 검색 결과를 종합
```

### **2.2 LLM을 이용한 질문 분류**

가장 간단하게 구현할 수 있는 방법은 LLM에게 질문의 복잡도를 분류하도록 하는 것이다.
예를 들어 다음과 같이 Prompt를 작성할 수 있다.
```
CLASSIFIER_PROMPT = """
당신은 RAG 시스템의 질문 분류기입니다.

사용자 질문을 분석하고 적절한 처리 전략을 선택하세요.

[분류 기준]

1. direct
   - 일반적인 개념 설명
   - 외부 지식 검색이 필요하지 않은 질문

2. simple_rag
   - 사내 문서 검색으로 답변할 수 있는 질문
   - 하나의 문서 또는 검색 결과로 충분한 질문

3. multi_hop
   - 여러 문서의 정보를 조합해야 하는 질문
   - 복수 단계의 검색이 필요한 질문

4. agentic
   - 복잡한 조사 및 계획이 필요한 질문
   - 여러 도구를 조합해야 하는 질문

5. web_search
   - 최신 정보나 외부 정보가 필요한 질문

[사용자 질문]
{question}

다음 JSON 형식으로 응답하세요.

{
    "strategy": "simple_rag",
    "reason": "사내 문서 검색으로 답변 가능한 질문"
}
"""
```

LLM은 다음과 같은 결과를 반환하도록 한다.
```
{
    "strategy": "multi_hop",
    "reason": "Checkpointer와 MemorySaver의 개념 및 사용 방법을 비교해야 하므로 여러 정보가 필요함"
}
```

이렇게 하면 질문을 분석한 결과를 바탕으로 실행 전략을 결정할 수 있다.

### **2.3 분류 결과를 구조화하는 방법**
실제 구현에서는 문자열보다 Enum이나 Pydantic을 이용한 구조화된 결과를 사용하는 것이 좋다.
```python
from typing import Literal
from pydantic import BaseModel, Field


class QueryClassification(BaseModel):

    strategy: Literal[
        "direct",
        "simple_rag",
        "multi_hop",
        "agentic",
        "web_search"
    ]

    reason: str = Field(
        description="전략을 선택한 이유"
    )
```

LLM에 구조화된 출력을 요청한다.
```python
classifier = llm.with_structured_output(
    QueryClassification
)

result = classifier.invoke(
    CLASSIFIER_PROMPT.format(
        question=question
    )
)

print(result.strategy)
print(result.reason)
```

이렇게 하면 분류 결과를 Python 코드에서 안정적으로 활용할 수 있다.

## **3. 장치 ② Strategy Routing**

Query Classification에서 질문의 유형을 분류했다면, 다음은 분류 결과에 따라 적절한 실행 경로를 선택하는 단계다.

LangGraph에서는 `add_conditional_edges()`를 활용한다.

### **3.1 Routing 함수**
```python
def route_query(state):

    strategy = state["classification"].strategy

    if strategy == "direct":
        return "generate"

    elif strategy == "simple_rag":
        return "retrieve"

    elif strategy == "multi_hop":
        return "multi_hop"

    elif strategy == "agentic":
        return "agent"

    elif strategy == "web_search":
        return "web_search"

    return "retrieve"
```

이 함수는 분류 결과에 따라 다음 Node를 선택한다.

### **3.2 Routing 구조**
```
             Query Classifier
                    |
                    v
               route_query
                    |
       +------------+------------+
       |            |            |
       v            v            v
    direct      simple_rag    multi_hop
       |            |            |
       v            v            v
    Generate      Retrieve    Multi Search
       |            |            |
       |            v            v
       |         Generate     Generate
       |            |            |
       +------------+------------+
                    |
                    v
                   END
```

중요한 것은 Routing 단계에서는 실제 검색을 수행하지 않는다는 것이다.
이 단계의 역할은 오직 **어떤 실행 전략을 사용할지 선택하는 것**이다.

## **4. 장치 ③ Strategy Execution**

선택한 전략에 따라 각각 다른 RAG 파이프라인을 실행한다.

### **4.1 Direct Answer**

간단한 일반 지식 질문은 Vector DB 검색 없이 LLM이 직접 답변한다.
```
사용자 질문
    |
    v
Query Classifier
    |
    v
Direct Answer
    |
    v
LLM
    |
    v
최종 답변
```

예시:
- Python이란 무엇인가?
- RAG의 의미는?
- HTTP와 HTTPS의 차이는?

단, 사내 정책이나 내부 문서에 근거해야 하는 질문이라면 단순해 보여도 내부 검색을 수행해야 한다.

### **4.2 Simple RAG**

하나의 검색 결과 또는 소수의 문서로 답변할 수 있는 질문이다.
```
사용자 질문
    |
    v
Retriever
    |
    v
Top-K 문서 검색
    |
    v
LLM
    |
    v
최종 답변
```

예시:
- 사내 개발 표준은 무엇인가?
- LangGraph Checkpointer의 역할은?
- 프로젝트 설정 파일의 위치는?

기본적인 Naive RAG 파이프라인을 재사용하면 된다.

### **4.3 Multi-hop RAG**

여러 문서에서 정보를 가져와 조합해야 하는 질문이다.

```
사용자 질문
    |
    v
질문 분해
    |
    v
하위 질문 생성
    |
    +--------------------+
    |                    |
    v                    v
검색 1                검색 2
    |                    |
    v                    v
문서 A                문서 B
    |                    |
    +---------+----------+
              |
              v
          정보 통합
              |
              v
          최종 답변
```

예시:
> LangGraph의 Checkpointer와 MemorySaver의 차이를 설명하고, 실제 대화 기록을 유지하는 방법을 알려줘.

이 질문을 다음과 같이 분리할 수 있다.

|하위 질문|검색 대상|
|---|---|
|Checkpointer의 역할은?|Checkpointer 문서|
|MemorySaver란?|MemorySaver 문서|
|대화 기록은 어떻게 유지하는가?|thread_id 및 Checkpointer 사용 문서|

각각 검색한 결과를 모아서 최종 답변을 생성한다.

### **4.4 Agentic RAG**

질문이 복잡하거나 검색 도구를 여러 번 조합해야 한다면 Agentic RAG를 실행한다.
```
사용자 질문
    |
    v
Agent
    |
    v
검색 전략 결정
    |
    v
Tool 실행
    |
    v
Observation
    |
    v
Agent 재판단
    |
    +----> 추가 검색
    |
    v
최종 답변
```

예시:
> 사내에서 사용하는 LangGraph 버전과 최신 LangGraph 버전의 차이를 분석하고 마이그레이션 시 주의사항을 정리해줘.

Agent가 다음과 같이 판단할 수 있다.
1. 사내 문서에서 현재 사용 버전 검색
2. 공식 문서에서 최신 버전 확인
3. 두 버전의 API 차이 조사
4. 마이그레이션 관련 문서 추가 검색
5. 자료를 종합하여 최종 답변 생성

### **4.5 Web Search**

최신 정보가 필요한 질문은 내부 문서 대신 외부 검색을 선택할 수 있다.

```
사용자 질문
    |
    v
Query Classifier
    |
    v
Web Search
    |
    v
최신 정보 검색
    |
    v
LLM 답변 생성
```

예시:
- 최신 LangGraph 버전은?
- 2026년 최신 AI 모델 동향은?
- 최근 발표된 Python 기능은?

실제 서비스에서는 외부 검색 결과도 별도의 출처 검증과 신뢰도 평가를 거치는 것이 좋다.

## **5. 장치 ④ Result Evaluation**

Adaptive RAG는 질문에 적합한 전략을 선택하는 것이 핵심이지만, 선택한 전략이 항상 올바른 결과를 보장하지는 않는다.

따라서 실행 결과를 평가하고 필요하면 다른 전략으로 전환하는 구조를 추가할 수 있다.

예를 들어 Simple RAG를 선택했지만 검색 결과가 부족한 경우다.

```
             Simple RAG
                  |
                  v
              문서 검색
                  |
                  v
             결과 평가
                  |
           +------+------+
           |             |
           v             v
         충분함         부족함
           |             |
           v             v
        Generate     Agentic RAG
                         |
                         v
                     추가 검색
                         |
                         v
                      Generate
```

평가 기준은 다음과 같이 구성할 수 있다.

|평가 항목|판단 내용|
|---|---|
|Relevance|검색 문서가 질문과 관련 있는가?|
|Sufficiency|답변에 필요한 정보가 충분한가?|
|Completeness|질문의 모든 요구사항을 충족하는가?|
|Groundedness|답변이 검색 근거에 기반하는가?|

Microsoft의 RAG 설계 가이드에서도 관련성, 완전성, 근거성을 평가하고 부족한 경우 재검색하는 접근을 제시한다.

Microsoft Learn

## **6. LangGraph로 Adaptive RAG 구현하기**

지금까지 설명한 구조를 LangGraph로 구현해 보자.

### **6.1 전체 Graph 구성**
```
                       START
                         |
                         v
                  classify_query
                         |
                         v
                    route_query
                         |
       +---------+-------+--------+---------+
       |         |       |        |         |
       v         v       v        v         v
     direct    retrieve multi_hop agent  web_search
       |         |       |        |         |
       |         v       |        |         |
       |      evaluate   |        |         |
       |         |       |        |         |
       |    +----+       |        |         |
       |    |            |        |         |
       |    v            v        v         v
       | generate     generate  generate  generate
       |    |            |        |         |
       +----+------------+--------+---------+
                         |
                         v
                        END
```

### **6.2 State 정의**
```python
from typing import TypedDict, Optional


class RAGState(TypedDict):

    question: str

    strategy: Optional[str]

    classification_reason: Optional[str]

    documents: list

    answer: Optional[str]

    is_sufficient: Optional[bool]
```

### **6.3 Query Classification Node**
```python
def classify_query(state):

    result = classifier.invoke(
        CLASSIFIER_PROMPT.format(
            question=state["question"]
        )
    )

    return {
        "strategy": result.strategy,
        "classification_reason": result.reason
    }
```

### **6.4 Retrieval Node**
```python
def retrieve(state):

    documents = retriever.invoke(
        state["question"]
    )

    return {
        "documents": documents
    }
```

### **6.5 Direct Answer Node**
```python
def direct_answer(state):

    response = llm.invoke(
        state["question"]
    )

    return {
        "answer": response.content
    }
```

### **6.6 Generate Node**
```python
def generate(state):

    context = "\n".join(
        doc.page_content
        for doc in state["documents"]
    )

    prompt = f"""
    다음 문서를 참고하여 질문에 답변하세요.

    [문서]
    {context}

    [질문]
    {state["question"]}
    """

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }
```

### **6.7 Router Node**
```python
def route_query(state):
    strategy = state["strategy"]

    if strategy == "direct":
        return "direct"

    elif strategy == "simple_rag":
        return "retrieve"

    elif strategy == "multi_hop":
        return "multi_hop"

    elif strategy == "agentic":
        return "agent"

    elif strategy == "web_search":
        return "web_search"

    return "retrieve"
```

### **6.8 Graph 구성**
```python
from langgraph.graph import (
    StateGraph,
    START,
    END
)


builder = StateGraph(RAGState)


# Node 등록
builder.add_node("classify", classify_query)
builder.add_node("direct", direct_answer)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)

builder.add_node("multi_hop", multi_hop)
builder.add_node("agent", agent)
builder.add_node("web_search", web_search)


# 시작
builder.add_edge(START, "classify")


# 전략 선택
builder.add_conditional_edges(
    "classify",
    route_query,
    {
        "direct": "direct",
        "retrieve": "retrieve",
        "multi_hop": "multi_hop",
        "agent": "agent",
        "web_search": "web_search"
    }
)


# 각 전략 실행 후 답변 생성
builder.add_edge("direct", END)
builder.add_edge("retrieve", "generate")
builder.add_edge("multi_hop", "generate")
builder.add_edge("agent", "generate")
builder.add_edge("web_search", "generate")

builder.add_edge("generate", END)


# Graph 컴파일
graph = builder.compile()
```

위 코드는 개념을 보여주는 단순화된 예제다. 실제 구현에서는 각 전략이 반환하는 State 형식을 통일해야 하며, `agent`, `multi_hop`, `web_search`는 별도로 구현해야 한다.

특히 Agentic RAG 자체가 최종 답변까지 생성하도록 구성했다면 별도의 `generate` Node를 중복 실행하지 않도록 조정해야 한다.

## **7. 질문 복잡도를 어떻게 판단할 것인가?**

Adaptive RAG를 실제 서비스에 적용할 때 중요한 부분이다.

단순히 LLM에게 질문이 복잡한지 물어보는 것만으로는 충분하지 않다.

다음과 같은 판단 기준을 조합하는 것이 좋다.

|판단 기준|예시|복잡도|
|---|---|---|
|질문의 독립성|단일 개념 설명|낮음|
|검색 문서 수|하나의 문서로 답변|낮음|
|정보 조합|여러 문서 비교|중간|
|추론 단계|여러 조건을 연결해야 함|높음|
|정보 출처|여러 데이터 소스 필요|높음|
|최신성|최신 외부 정보 필요|검색 경로 변경|

예를 들어 다음과 같이 판단할 수 있다.

```
질문 A:
Python의 Coroutine이란?

판단:
단순 개념 설명
전략: Direct Answer


질문 B:
사내 Python 개발 표준은?

판단:
사내 문서 검색 필요
전략: Simple RAG


질문 C:
사내 개발 표준과 최신 Python 권장 방식 비교

판단:
내부 문서 + 외부 정보 필요
전략: Agentic RAG


질문 D:
LangGraph Checkpointer와 MemorySaver의
차이 및 실제 사용 예제

판단:
여러 개념과 문서 조합 필요
전략: Multi-hop RAG
```

참고로 Adaptive-RAG 논문에서는 질문 복잡도에 따라 비검색 방식, 단일 검색 방식, 반복 검색 방식을 선택하는 접근을 제안한다. 학습 및 실험 과정에서는 질문 복잡도에 대한 학습 데이터를 구성하고 분류기를 학습시키는 방식도 사용한다.

aclweb.org

따라서 LLM 기반 분류 외에도 별도의 학습된 Classifier를 사용하는 방법이 있다.

## **8. Adaptive RAG 구현 방식 비교**

질문 분류기를 구현하는 방법은 크게 세 가지다.

|방식|설명|장점|
|---|---|---|
|Rule-based|키워드 및 규칙으로 분류|빠르고 결정론적|
|LLM-based|LLM이 질문을 분석하고 분류|유연하고 의미 파악에 유리|
|ML Classifier|학습된 모델로 복잡도 분류|반복적인 대량 요청에 효율적|

### **Rule-based 예시**
```python
def classify_by_rule(question):

    if "최신" in question:
        return "web_search"

    if "비교" in question or "차이" in question:
        return "multi_hop"

    if "사내" in question:
        return "simple_rag"

    return "direct"
```

단, 이런 규칙은 간단한 데모에 적합하며 실제 서비스에서는 질문의 의미를 제대로 구분하지 못할 수 있다.

### **LLM-based 예시**
```python
result = classifier.invoke({
    "question": question
})

strategy = result.strategy
```

질문의 의미와 요구사항을 분석하므로 보다 유연하다.

### **ML Classifier 예시**
```
사용자 질문
    |
    v
Embedding
    |
    v
Classification Model
    |
    v
Complexity Prediction
    |
    v
Strategy Routing
```

질문 복잡도에 대한 학습 데이터가 충분하다면 별도의 경량 분류 모델을 학습시켜 사용할 수 있다.

## **9. 최종 정리**

Adaptive RAG를 구현하는 데 필요한 핵심 장치는 다음과 같다.

|장치|담당 역할|LangGraph 구현|
|---|---|---|
|Query Classification|질문 유형 및 복잡도 분류|`classify_query`|
|Strategy Routing|처리 전략 선택|`add_conditional_edges()`|
|Strategy Execution|선택한 RAG 방식 실행|각 전략별 Node|
|Result Evaluation|결과의 충분성 평가|`evaluate`|
|State|분류 및 검색 결과 유지|`TypedDict`|
|Checkpointer|대화 및 실행 상태 유지|`compile(checkpointer=...)`|

### **Agentic RAG와 Adaptive RAG의 결정적인 차이**

두 개념은 비슷해 보이지만 의사결정 대상이 다르다.

|구분|Agentic RAG|Adaptive RAG|
|---|---|---|
|판단 대상|다음에 어떤 행동을 할 것인가?|어떤 RAG 전략을 사용할 것인가?|
|판단 시점|실행 과정 전반|주로 질문 입력 단계|
|주요 장치|Tool Calling, ReAct|Classifier, Router|
|실행 방식|반복적인 행동 결정|전략별 경로 선택|
|핵심|자율적인 실행|적응형 전략 선택|

물론 Adaptive RAG가 실행 도중 전략을 다시 선택하도록 만들 수도 있다.

**가장 중요한 차이를 한 문장으로 정리하면 다음과 같다.**

- Agentic RAG: 검색을 진행하면서 다음 행동을 스스로 결정한다.
- Adaptive RAG: 검색을 시작하기 전에 질문에 적합한 처리 전략을 선택한다.

실제 기업용 RAG 시스템에서는 Adaptive RAG를 최상위 Router로 두고, 그 하위에 Naive RAG, Corrective RAG, Agentic RAG를 배치하는 구조가 유용하다.

참고 자료:
1. [Adaptive-RAG: Learning to Adapt Retrieval-Augmented LLMs through Question Complexity (NAACL 2024)](https://aclanthology.org/2024.naacl-long.389/?utm_source=chatgpt.com)
2. [LangChain OpenTutorial - Adaptive RAG](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/17-langgraph/02-structures/07-langgraph-adaptive-rag?utm_source=chatgpt.com)
3. [Microsoft - Develop a RAG Solution](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-prompt-engineering?utm_source=chatgpt.com)