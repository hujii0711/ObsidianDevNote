
# Agentic RAG (Agentic Retrieval-Augmented Generation)

## 1. Agentic RAG란?

**Agentic RAG**는 AI Agent가 스스로 판단하고 필요한 정보를 검색(Retrieval)한 뒤, 검색 결과를 평가하고 추가 검색 여부까지 결정하면서 답변을 생성하는 지능형 RAG 아키텍처이다.

기존 RAG가 정해진 검색 파이프라인을 실행하는 방식이라면, <mark style="background:#d4b106">Agentic RAG는 LLM이 검색 과정 자체를 제어한다는 점</mark>이 핵심적인 차이이다.

### 1.1 일반 RAG와 Agentic RAG의 차이

#### 일반적인 RAG (Traditional RAG)
```
[고정된 파이프라인]
(검색 횟수, 검색 방식, 처리 순서가 사전에 정의되어 있습니다.)

사용자 질문
    ↓
Embedding 변환
    ↓
Vector DB 검색
    ↓
검색 결과 전달
    ↓
LLM 답변 생성
```

- 사전에 정의된 검색 파이프라인을 실행한다.
- 일반적으로 한 번의 검색 결과를 기반으로 답변을 생성한다.
- 검색 횟수와 검색 방식이 고정되어 있다.
- 검색 결과가 부족하더라도 추가 검색을 자동으로 수행하지 않는다.

#### Agentic RAG
```
[동적 판단 및 실행]
(LLM이 검색 전략과 추가 작업을 동적으로 결정합니다.)

사용자 질문
    ↓
AI Agent (질문 분석 및 계획)
    ↓
검색 도구 선택 및 실행
    ↓
검색 결과 평가
    ↓
충분한 정보인가?
    ├── YES → 답변 생성
    │
    └── NO → 검색 전략 변경 및 재검색
                  ↓
              결과 재평가
```

- LLM이 질문을 분석하고 검색 전략을 결정한다.
- 필요에 따라 여러 번 검색할 수 있다.
- 검색 결과의 적합성을 평가한다.
- 검색 결과가 부족하면 검색어를 변경하거나 다른 검색 도구를 사용한다.
- 복잡한 질문을 여러 단계로 나누어 처리할 수 있다.

### 1.2 일반 RAG와 Agentic RAG 비교

|비교 항목|일반 RAG|Agentic RAG|
|---|---|---|
|검색 방식|사전 정의|Agent가 판단|
|검색 횟수|일반적으로 1회|필요에 따라 반복|
|검색 전략|고정|동적 변경|
|검색 결과 평가|제한적|적합성 평가|
|외부 도구 활용|제한적|API, DB 등 활용|
|복잡한 질문|상대적으로 취약|여러 단계로 해결 가능|
|구현 난이도|낮음|높음|

---

## 2. Agentic RAG의 동작 과정

예를 들어 사용자가 다음과 같이 질문했다고 가정한다.

> WebSquare XML Editor에서 XML 변경 이벤트가 발생하면 LSP 서버까지 전달되는 전체 구조와 관련 코드를 설명해줘.

Agentic RAG는 다음과 같은 단계로 처리할 수 있다.

### 2.1 질문 분석 (Query Analysis)

사용자 질문의 의도를 분석하고 답변에 필요한 정보를 파악한다.

- XML Editor 구조
- Webview 이벤트 처리
- LSP Client / Server 통신 구조

### 2.2 검색 계획 수립 (Planning)

질문을 여러 개의 검색 작업으로 분리한다.

- XML 변경 이벤트 관련 코드 검색
- LSP 메시지 처리 코드 검색
- 이벤트 전달 경로 검색

### 2.3 검색 실행 (Retrieval)

Agent가 적절한 검색 도구를 선택하여 실행한다.

- Vector DB: 의미 기반 검색
- Elasticsearch BM25: 키워드 기반 검색
- File Search: 실제 소스코드 검색

### 2.4 검색 결과 평가 (Grading)

검색된 문서가 질문에 적합한지 평가한다.

- 관련성이 낮은 문서 제외
- 부족한 정보 확인
- 누락된 코드 경로 확인

### 2.5 추가 검색 (Refinement)

검색 결과가 부족하면 검색 전략을 변경한다.

예를 들어 `xmlDidChange` 검색 결과가 부족하다면 다음과 같은 키워드로 추가 검색할 수 있다.

- `custom/webviewHandler`
- `documentWithWebviewPanalMap`
- `custom/getUri`

### 2.6 최종 답변 생성 (Generation)

검색한 정보를 종합하여 실제 이벤트 전달 흐름과 관련 코드를 설명한다.

※ 모든 질문에 대해 반드시 모든 단계를 수행하는 것은 아니다. Agent가 검색 결과가 충분하다고 판단하면 추가 검색 없이 바로 답변을 생성할 수 있다.

---

## 3. Agentic RAG의 주요 구성 요소

| 구성 요소     | 역할                        |
| --------- | ------------------------- |
| LLM       | 판단, 계획, 검색 전략 결정          |
| Retriever | 문서 검색                     |
| Vector DB | 의미 기반 검색                  |
| BM25      | 키워드 기반 검색                 |
| Tool      | DB 검색, 파일 검색, API 호출 <중요> |
| Grader    | 검색 결과의 적합성 평가 <중요>        |
| Rewriter  | 검색 쿼리 개선 <중요>             |
| Generator | 최종 답변 생성                  |
| State     | 검색 이력과 중간 결과 관리 <중요>      |

특히 Agentic RAG에서는 Grader, Rewriter, Tool, State의 역할이 중요하다.

### 주요 구성 요소 설명

- **LLM**: 질문을 분석하고 검색할 대상과 방법을 결정한다.
- **Retriever**: 실제 문서 검색을 수행한다.
- **Grader**: 검색된 문서가 질문과 얼마나 관련 있는지 평가한다.
- **Rewriter**: 검색 결과가 부족하면 검색 쿼리를 개선한다.
- **Tool**: Vector DB, Elasticsearch, 파일 시스템, 외부 API 등의 기능을 제공한다.
- **State**: 검색 결과, 질문, 중간 판단 결과 등을 저장하고 노드 간 전달한다.
- **Generator**: 검색된 근거를 바탕으로 최종 답변을 생성한다.

---

## 4. LangGraph를 활용한 Agentic RAG 구현

LangGraph를 사용하면 Agentic RAG의 전체 흐름을 그래프로 구성할 수 있다.

### 4.1 전체 아키텍처

```
              START
                |
                v
         Query Analyzer
         (질문 분석 및 계획)
                |
                v
            Retriever
       (Vector DB / Elasticsearch(BM25) 검색)
                |
                v
             Grader
         (검색 결과 관련성 평가)
                |
          충분한 정보인가?
           /          \
         YES           NO
          |             |
          v             v
      Generator    Query Rewriter
          |         (검색어 개선)
          |             |
          |             |
          |        재검색 실행
          |             |
          |             └──────→ Retriever
          |
          v
          END
```

### 4.2 LangGraph 구현 예제

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class RAGState(TypedDict):
    question: str
    documents: list
    relevant: bool
    answer: str


def retrieve(state: RAGState):
    docs = retriever.invoke(state["question"])

    return {
        "documents": docs
    }


def grade(state: RAGState):
    # 검색 문서가 질문과 관련 있는지 평가
    relevant = check_relevance(
        state["question"],
        state["documents"]
    )

    return {
        "relevant": relevant
    }


def rewrite_query(state: RAGState):
    # 검색어 개선
    new_query = rewrite(state["question"])

    return {
        "question": new_query
    }


def generate(state: RAGState):
    answer = llm.invoke(
        build_prompt(
            state["question"],
            state["documents"]
        )
    )

    return {
        "answer": answer.content
    }


def route(state: RAGState):
    return (
        "generate"
        if state["relevant"]
        else "rewrite"
    )


graph = StateGraph(RAGState)

graph.add_node("retrieve", retrieve)
graph.add_node("grade", grade)
graph.add_node("rewrite", rewrite_query)
graph.add_node("generate", generate)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "grade")

graph.add_conditional_edges(
    "grade",
    route,
    {
        "generate": "generate",
        "rewrite": "rewrite"
    }
)

graph.add_edge("rewrite", "retrieve")
graph.add_edge("generate", END)

app = graph.compile()
```

위 코드는 Agentic RAG의 기본적인 구조를 보여주는 예제이다.

실제 운영 환경에서는 다음 사항을 추가해야 한다.

- 최대 재검색 횟수 제한
- 검색 실패 및 예외 처리
- 검색 결과 중복 제거
- 검색 결과의 신뢰도 평가
- 검색 결과에 대한 출처 관리
- State에 검색 이력 저장
- 무한 재검색 방지

---

## 5. Agentic RAG의 발전 형태

Agentic RAG와 관련된 대표적인 접근 방식은 다음과 같다.

|유형|특징|
|---|---|
|Adaptive RAG|질문 난이도에 따라 검색 여부와 방법 결정|
|Corrective RAG (CRAG)|검색 결과를 평가하고 부족하면 보정|
|Self-RAG|검색 필요성과 생성 답변을 자체 평가|
|Multi-Agent RAG|여러 Agent가 역할을 분담하여 검색 및 분석|
|Hybrid Agentic RAG|Vector, BM25, 외부 API 등을 동적으로 조합|

이러한 접근 방식은 서로 완전히 배타적인 아키텍처가 아니다. 예를 들어 Corrective RAG의 검색 평가 및 보정 방식을 Agentic RAG에 통합할 수 있다.

### 5.1 Adaptive RAG

질문의 복잡도에 따라 검색 전략을 선택하는 방식이다.

예를 들어 단순한 질문은 LLM이 바로 답변하고, 전문적인 기술 질문은 RAG를 실행하도록 구성할 수 있다.

### 5.2 Corrective RAG (CRAG)

검색 결과의 품질을 평가하고, 결과가 부족하거나 부정확하면 추가적인 검색을 수행하는 방식이다.

### 5.3 Self-RAG

검색이 필요한지 판단하고, 검색 결과와 생성된 답변의 적절성을 자체적으로 평가하는 방식이다.

### 5.4 Multi-Agent RAG

여러 Agent가 역할을 분담하여 협력하는 방식이다.

예를 들어 다음과 같이 구성할 수 있다.
- Search Agent: 문서 검색
- Analysis Agent: 검색 결과 분석
- Verification Agent: 근거 및 정확성 검증
- Answer Agent: 최종 답변 생성

### 5.5 Hybrid Agentic RAG

여러 검색 방식을 결합하여 사용하는 방식이다.

- Vector Search
- BM25 Search
- SQL Database
- File Search
- External API

Agent가 질문의 특성에 따라 적절한 검색 도구를 선택한다.

---

## 6. 기업 문서 검색 시스템에 적용

사내 기술 문서와 소스코드를 검색하는 RAG를 구축한다고 가정하면 다음과 같이 구성할 수 있다.

### 6.1 전체 아키텍처

```
                  사용자 질문
                      |
                      v
              RAG Agent (LangGraph)
                      |
             질문 분석, 검색 계획, 결과 평가
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
      Vector DB     BM25       File Search
       Search      Search      (소스코드)
          |           |           |
          +-----------+-----------+
                      |
                      v
                Reranker
                      |
                      v
                   Grader
                      |
                검색 결과 평가
                      |
             충분한 정보인가?
                /         \
              YES          NO
               |            |
               v            v
          Answer       Query Rewrite
          Generator         |
               |            |
               v         재검색
              END
```

### 6.2 검색 전략 예시

|질문 유형|적합한 검색 전략|
|---|---|
|일반적인 기술 질문|Vector Search|
|특정 클래스나 API 질문|BM25 Search|
|여러 파일의 연관 관계 질문|Vector + BM25 + File Search|
|구현 구조 분석|파일 검색 후 관련 코드 추가 검색|
|검색 결과가 불충분한 질문|Query Rewrite 후 재검색|

예를 들어 사용자가 특정 클래스의 동작 구조를 질문하면 다음과 같이 처리할 수 있다.

1. BM25로 클래스명과 메서드명을 검색한다.
    
2. 관련 파일을 찾는다.
    
3. 파일 내에서 메서드 호출 관계를 분석한다.
    
4. Vector Search로 관련 기술 문서를 검색한다.
    
5. 검색 결과를 종합하여 전체 동작 구조를 설명한다.


이처럼 단일 검색 결과에 의존하지 않고 여러 검색 도구를 조합하여 답변을 생성할 수 있다.

---

## 7. 핵심 정리

|구분|핵심 개념|
|---|---|
|RAG|검색한 문서를 기반으로 답변 생성|
|Agentic RAG|Agent가 검색 전략과 실행 과정을 제어|
|Adaptive RAG|질문에 따라 검색 전략을 조정|
|Corrective RAG|검색 결과의 오류 및 부족한 정보 보정|
|Self-RAG|검색 및 답변 품질을 자체 평가|
|Multi-Agent RAG|여러 Agent가 협업하여 문제 해결|

### 핵심 차이

**일반 RAG**

- 검색하는 방법이 사전에 정의되어 있다.
    
- LLM은 검색 결과를 이용해 답변을 생성한다.


**Agentic RAG**

- LLM이 검색할 대상과 검색 방법을 판단한다.
    
- 검색 결과의 적합성을 평가한다.
    
- 정보가 부족하면 추가 검색을 수행한다.
    
- 여러 도구를 조합하여 복잡한 문제를 해결한다.


따라서 단순한 사내 문서 질의응답이라면 일반 RAG로 시작하고, 여러 문서와 소스코드를 교차 분석하거나 복잡한 질문을 처리해야 한다면 Agentic RAG로 발전시키는 것이 합리적이다.




---

`/rag/graph/agentic`(레슨 3.2)는 클라이언트에서 렌더링되는 페이지라서, 소스인 [content-ch3.tsx:57-103](Demo/demo_next/src/app/rag/_lessons/content-ch3.tsx#L57-L103)를 읽었습니다. 이 레슨에서 보이는 것과 일반 개념을 나눠서 설명합니다.

## 1. 기본 RAG와의 차이

|       | 기본 RAG (3.1)                 | Agentic RAG (3.2)           |
| ----- | ---------------------------- | --------------------------- |
| 흐름    | `retrieve → generate`, 항상 고정 | 모델이 상황을 보고 경로를 정함           |
| 검색 여부 | 모든 질문에 무조건 검색                | 필요할 때만 검색                   |
| 비유    | 질문마다 도서관에 가는 사람              | 아는 건 바로 답하고, 모르면 도서관에 가는 사람 |

기본 RAG는 "안녕하세요"에도 검색하고, 검색 결과가 엉뚱해도 그 문서로 답을 만듭니다. Agentic RAG는 "검색할지"를 에이전트가 판단하게 해서 이런 낭비와 오답을 줄입니다.

## 2. 원래 구조 (큰 모델)

```python
agent = model.bind_tools([retriever_tool])          # 검색을 '도구'로 등록
builder.add_conditional_edges("agent", tools_condition)
```

1. 검색기(retriever)를 도구로 만들어 모델에 `bind_tools`로 붙입니다.
2. 모델이 질문을 보고 도구가 필요하면 `tool_calls`를 돌려줍니다.
3. `tools_condition`이 `tool_calls`의 유무를 봅니다. 있으면 `ToolNode`(검색 실행)로, 없으면 `END`로 갑니다.
4. 검색 결과는 다시 `agent`로 돌아갑니다. 모델은 결과가 부족하면 질의를 바꿔 다시 검색할 수도 있고, 충분하면 답합니다.

이 구조의 핵심은 **루프**입니다. 모델이 "검색 → 결과 확인 → 더 검색할지 판단"을 반복할 수 있습니다. 검색 횟수와 검색어를 모델이 정하는 점이 에이전트다운 부분입니다.

## 3. 이 레슨의 대체 구현

이 PC의 0.5B 모델은 도구 호출을 못 합니다. 그래서 같은 자리에 `decide` 노드를 두고 규칙과 점수로 판단합니다.

```python
def decide(state, config):
    if GREETING.search(state["question"]): return {"route": "respond"}   # 인사 → 검색 안 함
    score = vectorstore.similarity_search_with_relevance_scores(q, k=1)[0][1]
    return {"route": "retrieve" if score >= threshold else "respond", ...}
```

- 인사말이면 검색 없이 `respond`로 갑니다.
- 아니면 1위 문서의 유사도 점수를 구합니다. 점수가 `threshold`(기본 0.45) 이상이면 `retrieve → generate`, 미만이면 `respond`로 갑니다.
- 그래프 모양(조건부 엣지)은 원래 구조와 같습니다. 큰 모델로 바꾸면 `decide` 자리에 모델과 도구를 넣으면 됩니다.

## 4. 레슨에서 확인되는 결과

- **① `bind_tools` 시도**: `tool_calls`가 빈 목록입니다. 모델이 도구를 못 부르고 "Checkpointer는 AI 기반의 데이터 분석…"처럼 지어낸 답을 합니다. 도구 호출 능력이 Agentic RAG의 전제 조건임을 보여 줍니다.
- **기본 질문**(Checkpointer는 무엇을 저장하나요?): top_score 0.755로 retrieve 경로를 탑니다.
- **"안녕하세요!"**: 검색하지 않고(top_score가 null) 바로 respond로 답합니다.
- **"오늘 서울 날씨는?"**: top_score 0.349로 respond 경로를 탑니다. 검색을 건너뛴 판단은 맞습니다. 하지만 모델이 기온과 습도를 지어냅니다. 바로 답하는 쪽도 모르면 모른다고 하게 만들어야 한다는 뜻입니다. 0.5B 모델은 그 지시를 따르지 못했습니다.

## 5. 한계와 주의점

1. **라우팅 품질이 전체를 좌우합니다.** 판단이 틀리면 검색해야 할 질문을 건너뛰어 환각이 생기고, 필요 없는 검색은 비용만 늡니다.
2. **점수 임계값은 휴리스틱입니다.** 유사도가 낮다고 해서 지식베이스에 답이 없는 것은 아닙니다. 질문이 모호하거나 표현이 달라도 점수는 낮게 나옵니다.
3. **"검색 안 함" 경로의 안전장치가 필요합니다.** 날씨 예시처럼 모르는 것을 모른다고 답하게 하는 프롬프트나 거절 노드가 있어야 합니다.
4. **모델 크기에 의존합니다.** 진짜 Agentic RAG는 도구 호출을 안정적으로 하는 모델이 필요합니다.

## 6. 다음 레슨과의 관계

Agentic RAG는 "검색 전에" 판단합니다. 바로 다음의 3.3 Corrective RAG는 "검색 후에" 판단합니다.

- **Corrective RAG**: `grade`로 결과를 평가하고, 통과한 문서가 없으면 `rewrite`로 질의를 바꿔 다시 `retrieve`합니다. 정한 횟수를 넘으면 `give_up`으로 끝냅니다.
- **합치면**: 검색할지 판단(agentic) → 검색 → 결과 평가(corrective) → 필요하면 질의 재작성 후 재검색 → 답변. 실무의 Agentic RAG는 대개 이 두 가지를 합친 루프입니다.

원하시면 3.2를 큰 모델의 `bind_tools` + `ToolNode` 방식으로 바꾸는 코드도 정리해 드리겠습니다.