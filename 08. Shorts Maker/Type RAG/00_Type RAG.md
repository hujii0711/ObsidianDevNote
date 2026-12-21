
Naive RAG, Agentic RAG, Corrective RAG, Adaptive RAG는 모두 **검색 증강 생성(RAG, Retrieval-Augmented Generation)** 을 기반으로 하지만, 검색을 수행하는 방식과 검색 결과를 검증하는 방법, 그리고 LLM이 의사결정에 참여하는 수준에서 차이가 있다.

핵심 개념은 다음과 같다.
- **Naive RAG**: 질문을 검색하고 검색 결과로 답변한다.
    
- **Agentic RAG**: AI Agent가 검색 과정과 실행 단계를 스스로 결정한다.
    
- **Corrective RAG**: 검색 결과가 적절한지 평가하고 부족하면 보정한다.
    
- **Adaptive RAG**: 질문의 복잡도에 따라 적절한 검색 및 처리 전략을 선택한다.

## **1. 전체 구조 비교**

### **1.1 Naive RAG**

```
사용자 질문
    |
    v
문서 검색 (Retriever)
    |
    v
LLM 답변 생성
    |
    v
최종 답변
```

### **1.2 Agentic RAG**

```
사용자 질문
    |
    v
AI Agent (의사결정: 검색 여부, 검색 도구, 검색 반복 결정)
    |
    v
검색 도구 선택 및 실행
    |
    v
검색 결과 관찰 (Observation)
    |
    +-------> 추가 검색 및 도구 실행
    |              |
    |              +----> Agent
    |
    v
최종 답변
```

### **1.3 Corrective RAG**

```
사용자 질문
    |
    v
문서 검색
    |
    v
검색 결과 평가 (Grader: 관련성 및 신뢰도 판단)
    |
    v
검색 결과 적절성 판단
    |
    +-------------------+
    |                   |
    v                   v
적절한 결과           부적절한 결과
    |                   |
    v                   v
답변 생성             외부 검색 및 보정
    |                   |
    |                   v
    |                답변 생성
    |                   |
    +---------+---------+
              |
              v
          최종 답변
```

### **1.4 Adaptive RAG**

```
사용자 질문
    |
    v
질문 분석 및 전략 선택(질문 복잡도, 검색 필요성, 데이터 특성)
    |
    +---------------------------+-----------------------+
    |                           |                       |
    v                           v                       v
직접 답변(간단한 질문)      일반 RAG(단순 검색)        Agentic RAG(복잡한 질문)
    |                           |                       |
    v                           v                       v
LLM 생성                     문서 검색                 반복 검색
    |                           |                       |
    +---------------------------+-----------------------+
                                |
                                v
                             최종 답변
```

## **2. 각각의 상세 개념**

### **2.1 Naive RAG**

가장 기본적인 RAG 구조다.

사용자 질문을 임베딩하여 Vector DB에서 관련 문서를 검색하고, 검색된 문서를 LLM에 전달하여 답변을 생성한다.

**처리 과정**
1. 사용자가 질문을 입력한다.
2. 질문을 임베딩한다.
3. Vector DB에서 유사도가 높은 문서를 검색한다.
4. 검색된 문서를 프롬프트에 포함한다.
5. LLM이 문서를 기반으로 답변한다.

**예시**
- 질문: 대한민국 헌법 제10조의 내용은?
- 검색: 헌법 제10조가 포함된 문서 검색
- 생성: 검색된 문서를 바탕으로 답변

**특징**
- 구조가 단순하고 구현이 쉽다.
- 검색과 생성 과정이 정해진 파이프라인으로 동작한다.
- 검색 결과의 품질이 답변 품질에 직접적인 영향을 준다.
- 검색 결과가 부정확하더라도 별도의 검증 과정이 없다.

**적합한 환경**
- 사내 문서 검색
- 매뉴얼 검색
- FAQ 시스템
- 단순 지식 검색 서비스

### **2.2 Agentic RAG**

AI Agent가 검색 과정에 참여하여 검색 전략과 다음 행동을 스스로 결정하는 RAG다.

일반 RAG와 가장 큰 차이는 **검색을 단순히 실행하는 것이 아니라 검색 과정 자체를 의사결정 대상으로 취급한다는 점**이다.

**처리 과정**
1. 사용자 질문을 분석한다.
2. Agent가 필요한 작업을 계획한다.
3. 적절한 검색 도구를 선택한다.
4. 검색 결과를 Observation으로 관찰한다.
5. 결과가 부족하면 검색을 반복하거나 다른 도구를 사용한다.
6. 충분한 정보가 확보되면 최종 답변을 생성한다.

**예시**
- 질문: 2025년 국내 AI 산업의 주요 변화와 정부 정책을 비교해줘.
- Agent 판단: 사내 문서만으로는 부족하므로 외부 검색도 필요하다.
- 검색 1: 사내 AI 산업 보고서 검색
- 검색 2: 정부 정책 자료 검색
- Observation: 정부 정책 자료가 부족함
- 검색 3: 외부 웹 검색으로 보완
- 최종 답변: 각 자료를 종합하여 비교

**특징**
- LLM이 검색 도구와 실행 순서를 결정한다.
- 여러 번 검색할 수 있다.
- 여러 데이터 소스를 활용할 수 있다.
- 복잡한 질문이나 다단계 조사에 적합하다.
- 호출 횟수 증가로 비용과 지연 시간이 커질 수 있다.

**적합한 환경**
- 복잡한 사내 지식 탐색
- 조사형 AI
- 멀티스텝 업무 자동화
- 여러 데이터 소스를 활용하는 AI Agent

### **2.3 Corrective RAG (CRAG)**

Corrective RAG는 검색 결과의 품질을 평가하고, 결과가 부족하거나 부정확하면 이를 보정하는 방식이다.

핵심은 **검색 결과를 그대로 사용하지 않고 검색 결과의 적절성을 평가한다는 것**이다.

**처리 과정**
1. 사용자 질문을 입력한다.
2. 관련 문서를 검색한다.
3. 검색된 문서의 관련성을 평가한다.
4. 평가 결과에 따라 처리한다.

일반적으로 다음과 같이 구분할 수 있다.

|평가 결과|처리|
|---|---|
|Correct|검색 결과를 그대로 활용|
|Ambiguous|검색 결과를 추가 검토 및 보완|
|Incorrect|외부 검색 등으로 새로운 정보 확보|

검색 결과가 부족한 경우에는 웹 검색 등 외부 지식 소스를 활용할 수 있다.

**예시**
- 질문: 2026년 최신 LangGraph API 변경 사항은?
- 내부 문서 검색: 2025년 API 문서 검색
- 평가: 현재 질문과 문서의 시점이 맞지 않음
- 보정: 최신 공식 문서 검색
- 최종 답변: 최신 자료를 기준으로 답변

**특징**
- 검색 결과의 관련성 평가가 핵심이다.
- 부정확한 검색 결과를 걸러낼 수 있다.
- 외부 검색을 통해 지식을 보완할 수 있다.
- 평가 모델이나 검색 품질에 따라 결과가 달라진다.

**적합한 환경**
- 최신성이 중요한 지식 검색
- 검색 정확도가 중요한 기업 문서 시스템
- 내부 문서와 외부 지식을 함께 활용하는 시스템

참고로 CRAG는 단순히 검색 결과가 없으면 재검색하는 구조와 다르다. 검색된 지식의 품질을 평가하고, 필요하면 지식 정제 및 외부 정보 보완을 수행한다는 것이 핵심이다.

### **2.4 Adaptive RAG**

Adaptive RAG는 사용자 질문의 복잡도나 특성을 분석하여 적합한 RAG 전략을 동적으로 선택하는 방식이다.

핵심은 **모든 질문에 동일한 RAG 파이프라인을 적용하지 않는다는 것**이다.

**처리 과정**
1. 사용자 질문을 분석한다.
2. 질문의 복잡도와 검색 필요성을 판단한다.
3. 적절한 처리 전략을 선택한다.
4. 선택한 전략에 따라 답변을 생성한다.

**예시**

|질문|선택 전략|
|---|---|
|Python이란 무엇인가?|LLM 직접 답변|
|사내 개발 표준은 무엇인가?|Naive RAG|
|여러 문서의 내용을 비교해줘.|복수 문서 검색|
|검색 결과가 부족한데 최신 정보까지 조사해줘.|Corrective / Agentic RAG|

**특징**
- 질문에 따라 처리 전략을 변경한다.
- 불필요한 검색을 줄일 수 있다.
- 단순 질문은 빠르게 처리할 수 있다.
- 복잡한 질문은 반복 검색이나 Agent를 활용할 수 있다.
- 질문 분류 및 라우팅 로직의 품질이 중요하다.

**적합한 환경**
- 다양한 난이도의 질문을 처리하는 범용 AI 서비스
- 검색 비용 최적화가 필요한 시스템
- 여러 종류의 지식 소스를 사용하는 RAG 시스템

## **3. 4가지 방식 핵심 비교**

|구분|Naive RAG|Agentic RAG|Corrective RAG|Adaptive RAG|
|---|---|---|---|---|
|핵심 목적|검색 후 답변|자율적인 검색 수행|검색 품질 보정|전략 선택|
|검색 방식|고정|동적·반복|평가 후 보정|질문에 따라 선택|
|검색 결과 평가|기본적으로 없음|Agent가 판단 가능|핵심 기능|선택 전략에 따라 다름|
|외부 검색|기본적으로 없음|필요시 사용|부족하면 사용|선택적으로 사용|
|반복 검색|기본적으로 없음|가능|보정 과정에서 가능|선택된 전략에 따라 가능|
|구현 난이도|낮음|높음|중간~높음|높음|
|처리 비용|낮음|높을 수 있음|중간~높음|최적화 가능|

여기서 중요한 점은 네 가지가 서로 완전히 배타적인 기술은 아니라는 것이다.

예를 들어 Adaptive RAG에서 Corrective RAG를 선택하거나, Agentic RAG 내부에 Corrective RAG의 검색 평가 구조를 포함할 수도 있다.

## **4. LangGraph로 구현할 때의 차이**

LangGraph 관점에서 보면 구조적인 차이가 더 명확해진다.

|구분|주요 Node|주요 Edge|
|---|---|---|
|Naive RAG|retrieve, generate|고정 연결|
|Agentic RAG|agent, tools, generate|조건부 및 반복 연결|
|Corrective RAG|retrieve, grade_documents, web_search, generate|평가 결과에 따른 분기|
|Adaptive RAG|classify, retrieve, agent, generate|질문 유형에 따른 라우팅|

### **4.1 Naive RAG**

```python
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
```

검색과 답변 생성이 고정된 순서로 실행된다.

### **4.2 Agentic RAG**

```python
builder.add_node("agent", agent)
builder.add_node("tools", tool_node)

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")
```

Agent가 Tool 실행 여부를 결정하고, 실행 결과를 다시 받아 다음 행동을 판단한다.

### **4.3 Corrective RAG**

```python
builder.add_node("retrieve", retrieve)
builder.add_node("grade", grade_documents)
builder.add_node("web_search", web_search)
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade")

builder.add_conditional_edges(
    "grade",
    route_after_grading,
    {
        "generate": "generate",
        "web_search": "web_search"
    }
)

builder.add_edge("web_search", "generate")
builder.add_edge("generate", END)
```

검색 결과의 품질을 평가하고 평가 결과에 따라 다음 Node를 선택한다.

### **4.4 Adaptive RAG**

```python
builder.add_node("classify", classify_query)
builder.add_node("retrieve", retrieve)
builder.add_node("agent", agent)
builder.add_node("generate", generate)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_query,
    {
        "direct": "generate",
        "simple_rag": "retrieve",
        "complex_rag": "agent"
    }
)

builder.add_edge("retrieve", "generate")
builder.add_edge("agent", "generate")
builder.add_edge("generate", END)
```

질문을 분류하고, 질문 유형에 따라 실행할 Graph 경로를 선택한다.

위 코드는 각 방식의 개념을 보여주는 단순화된 구조다. 실제 구현에서는 State에 검색 문서, 평가 결과, 실행 이력 등을 저장해야 한다.

## **5. 어떤 방식부터 학습하고 구현하는 것이 좋을까?**

LangGraph를 이용해 RAG 시스템을 직접 개발한다면 다음 순서가 좋다.

### **1단계. Naive RAG**

기본적인 RAG 파이프라인 구현
- Embedding
- Vector Store
- Retriever
- Prompt Template
- LLM Generation

### **2단계. Corrective RAG**

검색 품질 개선
- Document Grader
- 검색 결과 관련성 평가
- Conditional Edge
- Web Search

### **3단계. Agentic RAG**

Agent 기반 검색 제어
- Tool Calling
- ReAct 패턴
- Agent Planning
- Observation
- 반복 검색

### **4단계. Adaptive RAG**

전략 통합 및 최적화
- Query Classification
- Query Routing
- 전략별 Graph 구성
- 비용 및 성능 최적화

## **6. 통합 RAG 아키텍처 예시**

실제 기업 내부 문서 RAG를 구축한다면 네 가지 방식을 결합하여 사용할 수 있다.

```
                  사용자 질문
                      |
                      v
               Adaptive Router
              (질문 유형 및 복잡도 분석)
                      |
                      v
                Naive RAG 검색
                      |
                      v
               Corrective Grader
               (검색 결과 품질 검증)
                      |
             +--------+--------+
             |                 |
             v                 v
          적절함             부족함
             |                 |
             v                 v
          답변 생성        Agentic RAG
                              |
                              v
                         추가 검색
                              |
                              v
                         결과 관찰
                              |
                              v
                         최종 답변
```

이러한 통합 구조는 사내 기술 문서나 개발 표준을 검색하는 기업용 RAG 시스템에서 유용하게 활용할 수 있다.

다만 모든 질문에 모든 단계를 실행할 필요는 없으며, Router가 필요한 단계만 선택하도록 만드는 것이 중요하다.

## **7. 최종 핵심 정리**

|유형|핵심 질문|핵심 개념|
|---|---|---|
|Naive RAG|무엇을 검색해서 답변할까?|Retrieval + Generation|
|Agentic RAG|어떤 도구를 사용하고 어떻게 조사할까?|Agent + Tool Calling|
|Corrective RAG|검색한 자료가 정확하고 적절한가?|Retrieval Evaluation|
|Adaptive RAG|이 질문에는 어떤 전략이 적합한가?|Query Classification + Routing|

**가장 중요한 차이**
- Naive RAG는 검색과 생성이라는 기본 파이프라인이다.
- Agentic RAG는 Agent가 검색과 실행 과정을 주도한다.
- Corrective RAG는 검색 결과가 올바른지 검증하고 보정한다.
- Adaptive RAG는 질문에 따라 어떤 검색 전략을 사용할지 선택한다.

네 가지는 경쟁 관계라기보다는 서로 결합할 수 있는 RAG 설계 패턴이다.

---

네. 유형별 RAG를 공부할 수 있는 **공식 문서, 연구 논문, 프레임워크 튜토리얼**이 존재합니다.

다만 한 가지 구분할 필요가 있습니다.
- **Naive RAG, Corrective RAG, Adaptive RAG, Agentic RAG**는 모두 동일한 기관이 정한 공식 표준 분류가 아닙니다.
- 일부는 연구 논문에서 제안한 아키텍처이고, 일부는 여러 구현 방식에서 사용되는 설계 패턴입니다.
- 따라서 연구 논문으로 개념을 이해하고, LangGraph 공식 문서로 구현하는 학습 방법을 추천합니다.

## **1. 유형별 공식 자료**

|RAG 유형|대표적인 학습 자료|자료 성격|
|---|---|---|
|Naive RAG|RAG 원논문, LangChain Retrieval 문서|기초 개념 및 구현|
|Corrective RAG|CRAG 논문, LangGraph 튜토리얼|연구 및 구현|
|Adaptive RAG|Adaptive-RAG 논문|연구|
|Agentic RAG|LangGraph 공식 튜토리얼|구현 및 아키텍처|

## **2. 유형별 상세 자료 및 링크**

### **① Naive RAG — 기본 RAG**

학습 시작점

**추천 자료 2개**

1. [**Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks**](https://arxiv.org/abs/2005.11401?utm_source=chatgpt.com)
- 2020년 NeurIPS 발표 논문
- RAG의 기본 개념과 검색 기반 생성 구조를 제안한 대표적인 원논문
- Parametric Memory와 Non-parametric Memory의 결합 이해

1. [**LangChain 공식 Retrieval 문서**](https://docs.langchain.com/oss/python/deepagents/retrieval?utm_source=chatgpt.com)
- Document Loader
- Text Splitter
- Embedding
- Vector Store
- Retriever
### **② Corrective RAG (CRAG)**

**추천 자료 2개**
1. [**Corrective Retrieval Augmented Generation**](https://arxiv.org/abs/2401.15884?utm_source=chatgpt.com)
- 2024년 발표 논문
- 검색 결과의 품질을 평가하는 Retrieval Evaluator
- 검색 결과가 부정확할 때 외부 웹 검색으로 보완
- Knowledge Refinement를 통한 불필요한 정보 제거

1. [**LangChain - Self-Reflective RAG with LangGraph**](https://www.langchain.com/blog/agentic-rag-with-langgraph?utm_source=chatgpt.com)
- LangGraph로 CRAG 구현 흐름 이해
- Document Grading
- Conditional Routing
- Web Search Fallback
- Query Rewrite

### **③ Adaptive RAG**

연구 논문 중심
**추천 자료**
1. [**Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity**](https://aclanthology.org/2024.naacl-long.389/?utm_source=chatgpt.com)
- 2024년 NAACL 발표 논문
- 질문의 복잡도에 따른 검색 전략 선택
- No Retrieval, Single-step Retrieval, Iterative Retrieval
- 질문 복잡도를 분류하는 Classifier 활용

1. [**LangChain OpenTutorial - Adaptive RAG**](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/17-langgraph/02-structures/07-langgraph-adaptive-rag?utm_source=chatgpt.com)
- LangGraph 기반 Adaptive RAG 구현 예제
- 질문 분석
- Web Search와 내부 문서 검색 라우팅
- 검색 결과 보정

참고로 두 번째 자료는 LangChain 공식 제품 문서가 아니라 커뮤니티 기반 튜토리얼입니다.

### **④ Agentic RAG**

LangGraph 구현 추천)

**추천 자료 2개**
1. [**LangGraph - Build a custom RAG agent**](https://docs.langchain.com/oss/python/langgraph/agentic-rag?utm_source=chatgpt.com)
	- LangGraph 공식 튜토리얼
	- Retrieval Tool 구현
	- Agent가 검색 여부 결정
	- Document Grading
	- Query Rewrite
	- Conditional Edge를 이용한 실행 흐름 구성

2. [**LangChain - Retrieval**](https://docs.langchain.com/oss/python/deepagents/retrieval?utm_source=chatgpt.com)
	- 2-Step RAG와 Agentic RAG 비교
	- Agent 기반 검색 및 실행
	- 검색 도구를 Agent에 연결하는 방법

## **3. 추가로 공부하면 좋은 RAG 연구**

위 네 가지 외에도 다음 두 가지는 함께 공부하는 것을 추천합니다.

|유형|핵심 개념|공식 연구 자료|
|---|---|---|
|Self-RAG|모델이 검색 필요성과 답변 품질을 스스로 평가|[ICLR 2024 논문](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html?utm_source=chatgpt.com)|
|Hybrid RAG|여러 검색 방식과 검증 과정을 결합|[LangChain Retrieval 문서](https://docs.langchain.com/oss/python/deepagents/retrieval?utm_source=chatgpt.com)|

특히 Self-RAG는 Corrective RAG와 함께 공부하면 좋습니다.
- Corrective RAG: 검색 결과를 평가하고 검색 과정을 보정
- Self-RAG: 모델이 검색 필요성, 검색 근거, 생성 결과를 자체적으로 평가

## **4. 추천 학습 자료 순서**

실제로 공부할 때는 아래 순서로 진행하면 좋겠습니다.

|순서|학습 자료|학습 목표|
|---|---|---|
|1|RAG 원논문|RAG 기본 개념 이해|
|2|LangChain Retrieval|기본 RAG 구현|
|3|CRAG 논문|검색 결과 평가 방식 이해|
|4|LangGraph Self-Reflective RAG|Corrective RAG 구현|
|5|Adaptive-RAG 논문|질문 복잡도 기반 전략 선택|
|6|Adaptive RAG 튜토리얼|Router 구현|
|7|LangGraph Agentic RAG|Agent Tool Calling 및 반복 실행|
|8|Self-RAG 논문|자체 평가 및 검색 제어 이해|

## **5. 공식 자료를 찾을 때 유용한 사이트**

[LangChain Logo PNG Vector (SVG) Free Download](https://images.openai.com/static-rsc-4/z5XkAAVhCgViUN2BonrSvbHFna5avSh6A3TCGPtvXScnnJLdrLJZZXc2ZIpgqqNKgOFs6peovYgYLZLfp3FFzkfLTUHAlUf-h-eJk7ETHNjJgRAjE8FPYIllzBj4jPA8ogPgkW9IQkg2vDhZiZPqjtZs-MXYRjuioBL63zxQd3U?purpose=inline)

**LangChain**
RAG 및 LangGraph 구현 문서
[공식 문서](https://docs.langchain.com/?utm_source=chatgpt.com)
[Cognee - Open-Source Agent Memory Platform](https://images.openai.com/static-rsc-4/wL63mMHjP9A4nG7QHBfJUeUo29Z8_5vwHzEJEymfNWI92wcSfSDSK3DN1KAjBF_KzENTQBuV3lOp_Bv2N5i2LyVyNRI9nROlb71BDgT896s6U_MgivtiGv0HgtO85XYEOz2GSWE5NlbnVCiV7-B4wYrSpb_REXAGSUVIU9MrWjU?purpose=inline)

**LangGraph**
Graph 기반 Agent 및 RAG 구현
[공식 문서](https://docs.langchain.com/oss/python/langgraph/overview?utm_source=chatgpt.com)
[LlamaIndex Chat UI](https://images.openai.com/static-rsc-4/ygZtzpAN2r2TP5lvvo-gPcEPaliJFvIfdPrD5cRCEEhahJH17yoG-1SsZ9KPZ3lIowI5R_ki1P_ro10N3zZN0oOKBkJOpaFYsIGCsQmLpbGgxzw2Fy_z6UOzXL7B1pRIvMVa7tuGADxBHDnmDReKI_RP7uyLrBWgP1AAUy3utP8?purpose=inline)

**LlamaIndex**
RAG 및 데이터 연결 전문 프레임워크
[공식 문서](https://developers.llamaindex.ai/python/framework/?trk=public_post_comment-text&utm_source=chatgpt.com)
[Habitat-GS: A High-Fidelity Navigation Simulator with Dynamic Gaussian Splatting](https://images.openai.com/static-rsc-4/VWIZ7E_UMS4IBW-nE4IbCceMyY68qm4DqujY8zHNyzSTqHN1UHdqUgr-5QQhxfYvu53rKwdL8BGPyFSFmwwckxnWYjCtKpt8ujKHLmR05fGPMvXvJVY345UlW6AqLqxw7K2b4AFn6-sXkn5hVxs3zf7SXB_aKo_E1g78oQkJpx4?purpose=inline)

**Hugging Face**
논문, 모델, 데이터셋 및 구현 코드
[논문 검색](https://huggingface.co/papers?utm_source=chatgpt.com)
[ACL Anthology (@aclanthology) on X](https://images.openai.com/static-rsc-4/ihYopqpKJ9t4u0LD2N2FtBZJ9yKxNOivqYJ83OSn_MwVpIBT2tjVNba6WZ82UwSFR_9eEF6OfBYPU7-svWMtkK_7OjBtLtfqh-BvQNsEBjNU2Noxk58lpB-CSkzzMECcmyHjjVHfvTAaWUtbg8MpIHdB2hlAdvpCxEKlJa5b1oU?purpose=inline)

**ACL Anthology**
NAACL, ACL 등 NLP 연구 논문
[논문 검색](https://aclanthology.org/?utm_source=chatgpt.com)

**제 추천은 LangGraph 공식 문서를 중심으로 구현하고, 각 유형의 원논문을 보조 학습 자료로 활용하는 것입니다.** 논문만 읽으면 실제 구현 구조를 잡기 어렵고, 튜토리얼만 보면 각 아키텍처가 왜 필요한지 이해하기 어렵기 때문입니다.