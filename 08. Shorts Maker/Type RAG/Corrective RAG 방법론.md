
# **Corrective RAG에서 검색 결과의 적절성을 평가하는 방법**

Corrective RAG(CRAG)에서 가장 중요한 부분은 **Retriever가 가져온 문서가 실제 사용자 질문에 답변할 수 있는 적절한 근거인지 판단하는 과정**이다.

일반적인 Naive RAG에서는 검색 결과의 유사도가 높으면 그대로 LLM에 전달한다. 반면 Corrective RAG에서는 검색된 문서를 별도의 Evaluator(Grader)가 평가한 후, 평가 결과에 따라 다음 처리 과정을 결정한다.

대표적으로 다음 세 가지 방법을 사용할 수 있다.
1. **Similarity Score**: 검색 유사도 점수로 평가
2. **LLM-based Grader**: LLM이 질문과 문서의 관련성을 판단
3. **Cross-Encoder Reranker**: 질문과 문서의 연관성을 정밀하게 재평가

실제 시스템에서는 이 방법들을 조합해서 사용하는 것도 가능하다.

## **1. 검색 결과 평가의 전체 흐름**

```
사용자 질문
    |
    v
Retriever
    |
    v
검색 문서 Top-K
    |
    v
Document Grader
    |
    +-----------------------+
    |                       |
    v                       v
관련성 있음              관련성 부족
    |                       |
    v                       v
문서 채택               문서 제외
    |                       |
    |                       v
    |                  Query 재작성
    |                       |
    |                       v
    |                  추가 검색
    |                       |
    +-----------+-----------+
                |
                v
          최종 Context 구성
                |
                v
           LLM 답변 생성
```

여기서 Document Grader는 검색된 문서 각각을 평가하는 역할을 한다.
예를 들어 사용자 질문이 다음과 같다고 가정하자.
**질문: LangGraph에서 Checkpointer의 역할은 무엇인가?**
Retriever가 다음 문서 3개를 가져왔다고 가정한다.

| 문서   | 내용                               | 평가    |
| ---- | -------------------------------- | ----- |
| 문서 A | LangGraph Checkpointer의 상태 저장 기능 | 적절    |
| 문서 B | LangGraph State와 Graph 구조        | 부분 관련 |
| 문서 C | Python ThreadPoolExecutor 설명     | 부적절   |

이때 Document Grader가 각 문서의 관련성을 판단하여 문서 A와 B만 Context로 전달하고 문서 C는 제외한다.

## **2. 평가 방법 ① Similarity Score**

가장 기본적인 평가 방법이다.
사용자 질문과 검색 문서를 각각 Embedding으로 변환한 뒤 벡터 간 유사도를 계산한다.
대표적으로 Cosine Similarity를 사용한다.
\[ Similarity(A,B)=\frac{A\cdot B}{\|A\|\|B\|} \]

여기서:
- A: 사용자 질문의 Embedding 벡터
- B: 검색 문서의 Embedding 벡터

**예시**

|문서|유사도 점수|평가|
|---|---|---|
|문서 A|0.92|적절|
|문서 B|0.81|적절|
|문서 C|0.43|부적절|

임계값을 0.7로 설정하면 다음과 같이 처리할 수 있다.

```
def grade_by_similarity(score: float) -> bool:
    return score >= 0.7
```

**장점**
- 구현이 간단하다.
- 별도의 LLM 호출이 필요 없다.
- 처리 속도가 빠르다.

**단점**
- 의미적으로 유사하더라도 실제 답변 근거가 아닐 수 있다.
- 질문에 대한 답변 가능 여부를 직접 판단하지 못한다.
- 임계값을 데이터 특성에 맞게 조정해야 한다.

예를 들어 Checkpointer와 State는 의미적으로 연관성이 높지만, Checkpointer의 역할을 직접 설명하지 않는 문서도 높은 유사도를 가질 수 있다.

따라서 Similarity Score만으로 Corrective RAG의 품질을 보장하기는 어렵다.

## **3. 평가 방법 ② LLM-based Grader**

LLM을 평가자로 사용하는 방법이다.
검색된 문서를 LLM에 전달하고, 사용자 질문에 답변하는 데 해당 문서가 적절한 근거인지 판단하도록 한다.
단순히 문서와 질문의 의미가 비슷한지를 평가하는 것이 아니라 **문서가 질문에 필요한 정보를 실제로 제공하는지** 판단할 수 있다는 장점이 있다.

### **3.1 평가 과정**

```
사용자 질문
    |
    v
검색된 문서
    |
    v
LLM Grader
    |
    v
질문과 문서의 관련성 평가
    |
    +-------------------+
    |                   |
    v                   v
  Relevant          Irrelevant
    |                   |
    v                   v
  채택                제외
```

### **3.2 LLM Grader Prompt 예시**

다음과 같이 평가 전용 Prompt를 구성할 수 있다.
```python
GRADER_PROMPT = """
당신은 RAG 시스템의 검색 결과 평가자입니다.

사용자 질문과 검색된 문서를 비교하여
문서가 질문에 답변하는 데 적절한 근거인지 평가하세요.

[평가 기준]
1. 문서가 질문의 핵심 주제를 다루는가?
2. 질문에 필요한 정보를 실제로 포함하고 있는가?
3. 단순히 관련 용어만 포함하고 있는 것은 아닌가?

[사용자 질문]
{question}

[검색 문서]
{document}

다음 JSON 형식으로만 응답하세요.

{
    "relevant": true,
    "reason": "질문에 필요한 정보를 포함하고 있음"
}
"""
```
LLM은 다음과 같은 결과를 반환할 수 있다.

**평가 결과 예시**
```
{
    "relevant": true,
    "reason": "Checkpointer의 상태 저장 및 복구 기능을 설명하고 있음"
}
```

또는

```
{
    "relevant": false,
    "reason": "Python ThreadPoolExecutor에 관한 내용으로 질문과 관련이 없음"
}
```

### **3.3 점수 기반 평가도 가능**

단순 Boolean 대신 0~10점으로 평가하도록 만들 수도 있다.

```
{
    "score": 9,
    "relevant": true,
    "reason": "질문의 핵심 개념을 직접 설명하고 있음"
}
```

예를 들어 다음과 같이 처리한다.

|점수|평가|처리|
|---|---|---|
|8~10|관련성 높음|채택|
|5~7|부분 관련|추가 검토|
|0~4|관련성 낮음|제외|

**장점**
- 문맥과 의미를 종합적으로 판단할 수 있다.
- 단순 유사도보다 질문에 대한 답변 가능성을 잘 평가할 수 있다.
- 평가 기준을 Prompt로 유연하게 정의할 수 있다.

**단점**
- LLM 호출 비용이 발생한다.
- 평가 시간이 추가된다.
- LLM 자체의 판단 오류가 발생할 수 있다.
- 동일한 입력에도 평가 결과가 달라질 수 있다.

## **4. 평가 방법 ③ Cross-Encoder Reranker**

<mark style="background:#d4b106">Reranker는 검색된 문서를 사용자 질문과 다시 비교하여 관련성 순위를 재평가하는 모델</mark>이다.
일반적인 Embedding 검색은 질문과 문서를 각각 벡터로 변환하여 비교한다.
반면 Cross-Encoder는 질문과 문서를 함께 입력하여 두 텍스트 사이의 관련성을 직접 계산한다.

### **4.1 Bi-Encoder와 Cross-Encoder 비교**

**Bi-Encoder**
```
사용자 질문                검색 문서
    |                         |
    v                         v
Embedding Model          Embedding Model
    |                         |
    v                         v
질문 벡터                  문서 벡터
    |                         |
    +------------+------------+
                 |
                 v
          Cosine Similarity
                 |
                 v
           유사도 점수
```

**Cross-Encoder**
```
사용자 질문
    +
검색 문서
    |
    v
Cross-Encoder Model
    |
    v
질문과 문서의 관련성 점수
```

Cross-Encoder는 질문과 문서의 상호작용을 직접 분석하기 때문에 보다 정밀한 순위 재평가에 유리하다.

### **4.2 처리 예시**

Retriever가 5개 문서를 가져왔다고 가정하자.

|문서|기존 검색 순위|Reranker 점수|재평가|
|---|---|---|---|
|문서 A|1|0.62|3위|
|문서 B|2|0.94|1위|
|문서 C|3|0.87|2위|
|문서 D|4|0.31|4위|
|문서 E|5|0.12|5위|

기존 검색에서는 문서 A가 가장 높은 순위였지만, Reranker 평가에서는 문서 B가 가장 적절한 문서로 판단되었다.
따라서 Reranker를 통해 상위 문서를 다시 선정할 수 있다.

### **4.3 Python 구현 예시**

Hugging Face의 Cross-Encoder 계열 모델을 사용할 수 있다.

```python
from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "BAAI/bge-reranker-v2-m3"
)

question = "LangGraph Checkpointer의 역할은?"

documents = [
    "Checkpointer는 Graph의 상태를 저장하고 복구한다.",
    "Python ThreadPoolExecutor는 스레드 작업을 관리한다.",
    "LangGraph State는 노드 간 데이터를 전달한다."
]

pairs = [
    [question, doc]
    for doc in documents
]

scores = model.predict(pairs)

ranked = sorted(
    zip(documents, scores),
    key=lambda x: x[1],
    reverse=True
)

for doc, score in ranked:
    print(score, doc)
```

**장점**
- 질문과 문서의 관련성을 정밀하게 평가할 수 있다.
- LLM 생성 모델보다 가볍게 운영할 수 있는 모델을 선택할 수 있다.
- 검색 순위를 재조정하는 데 효과적이다.

**단점**
- 모든 문서에 대해 모델 추론이 필요하다.
- 대량의 문서를 평가하면 처리 시간이 증가한다.
- Reranker 점수가 실제 답변 가능성을 완전히 보장하지는 않는다.

참고로 Reranker 점수는 모델마다 의미와 범위가 다르므로 0.7과 같은 고정 임계값을 모든 모델에 공통으로 적용하면 안 된다.

## **5. Corrective RAG에서 3가지 평가 방법 비교**

|구분|Similarity Score|LLM Grader|Cross-Encoder|
|---|---|---|---|
|평가 기준|벡터 유사도|문맥 및 질문 관련성|질문과 문서의 상호작용|
|평가 방식|수치 계산|LLM 판단|모델 추론|
|정확도|상대적으로 제한적|평가 Prompt에 따라 높음|정밀한 순위 평가에 유리|
|비용|낮음|높을 수 있음|모델 및 문서 수에 따라 다름|
|속도|빠름|상대적으로 느림|중간|
|주요 목적|1차 필터링|문서 적절성 판단|검색 순위 재평가|

실무에서는 다음과 같은 조합을 고려할 수 있다.

```
Retriever
    |
    v
Similarity Score
    |
    v
1차 문서 필터링
    |
    v
Cross-Encoder Reranker
    |
    v
상위 문서 선정
    |
    v
LLM Grader
    |
    v
최종 문서 적절성 평가
```

다만 모든 단계가 반드시 필요한 것은 아니다. 데이터 규모와 응답 지연 시간, 평가 정확도에 따라 선택하면 된다.

## **6. 검색 결과 평가 후 Corrective 처리 방법**

검색 결과를 평가했다면 다음 단계는 평가 결과에 따라 Graph의 실행 경로를 분기하는 것이다.
대표적으로 세 가지 상태를 사용할 수 있다.

|상태|의미|다음 처리|
|---|---|---|
|Correct|충분히 적절한 문서 확보|답변 생성|
|Ambiguous|일부 관련되지만 근거 부족|문서 정제 및 추가 검색|
|Incorrect|적절한 문서를 확보하지 못함|검색어 재작성 및 외부 검색|

### **처리 구조**
```
           Retrieve
               |
               v
          Grade Documents
               |
       +-------+-------+
       |       |       |
       v       v       v
    Correct Ambiguous Incorrect
       |       |       |
       v       v       v
    Generate Refine  Web Search
               |       |
               |       v
               |    Refine
               |       |
               +---+---+
                   |
                   v
                Generate
                   |
                   v
                  END
```

여기서 중요한 것은 문서 하나하나의 평가 결과만으로 최종 판단하지 않는다는 점이다.

예를 들어 검색 결과 10개 중 1개만 관련성이 있다고 평가되었다면, 해당 문서 하나만으로 질문 전체에 답변할 수 있는지 별도로 판단해야 한다.

따라서 다음 두 가지 평가가 필요하다.
1. **Document-level Grading**: 개별 문서가 질문과 관련 있는가?
2. **Query-level Grading**: 전체 검색 결과가 질문에 답변하기에 충분한가?

## **7. Document-level과 Query-level 평가의 차이**

이 부분은 실제 RAG 시스템을 구현할 때 특히 중요하다.

### **7.1 Document-level Grading**

각 문서가 질문과 관련 있는지를 개별적으로 평가한다.

```
질문: LangGraph Checkpointer의 역할은?

문서 A → Relevant
문서 B → Relevant
문서 C → Irrelevant
문서 D → Relevant
문서 E → Irrelevant
```

### **7.2 Query-level Grading**

개별 문서의 관련성을 넘어 전체 검색 결과가 질문에 충분히 답변할 수 있는지 판단한다.
예를 들어 다음과 같다.
```
질문:
LangGraph Checkpointer의 역할과
사용 방법을 설명해줘.

검색 결과:
문서 A → Checkpointer의 역할 설명
문서 B → State 저장 방식 설명
문서 C → Checkpointer 관련 개념 설명

평가:
관련 문서는 확보했지만
실제 코드 사용 방법에 대한 근거가 부족함.

결과:
Ambiguous → 추가 검색
```

즉, 개별 문서는 모두 관련성이 높더라도 질문의 일부에 필요한 정보가 빠져 있을 수 있다.
Microsoft의 RAG 평가 가이드에서도 검색 근거의 관련성과 생성 답변의 완전성 등을 별도로 평가하는 것을 권장한다.

## **8. LangGraph 구현 시 추천 구조**

지금까지 설명한 평가 방식을 LangGraph에 적용한다면 다음과 같은 구조를 추천한다.
```
                START
                  |
                  v
               Retrieve
                  |
                  v
             Reranker
                  |
                  v
          Grade Documents
                  |
                  v
          Grade Query Context
                  |
          +-------+-------+
          |       |       |
          v       v       v
       Correct Ambiguous Incorrect
          |       |       |
          |       v       v
          |    Rewrite   Web Search
          |       |       |
          |       +---+---+
          |           |
          |           v
          |        Retrieve
          |           |
          +-----------+
                  |
                  v
               Generate
                  |
                  v
                 END
```

여기서 각 Node의 역할은 다음과 같다.

| Node                | 역할                  |
| ------------------- | ------------------- |
| Retrieve            | Vector DB에서 문서 검색   |
| Reranker            | 검색 문서의 관련성 순위 재평가   |
| Grade Documents     | 개별 문서 적절성 평가        |
| Grade Query Context | 전체 검색 결과의 답변 가능성 평가 |
| Rewrite             | 검색어 재작성             |
| Web Search          | 외부 지식 검색            |
| Generate            | 최종 답변 생성            |

실제 운영에서는 무한 반복을 방지하기 위해 재검색 횟수 제한과 종료 조건도 필요하다.

## **9. 최종 정리**

Corrective RAG의 검색 결과 평가를 이해할 때 다음 세 가지를 구분하면 된다.

|평가 기술|판단하는 내용|
|---|---|
|Similarity Score|질문과 문서의 의미가 얼마나 유사한가?|
|Cross-Encoder|질문과 문서가 얼마나 밀접하게 연관되어 있는가?|
|LLM Grader|문서가 질문에 답변할 수 있는 근거를 제공하는가?|

그리고 이 평가를 두 단계로 나눈다.
- Document-level: 개별 문서의 관련성 평가
- Query-level: 전체 검색 결과의 충분성 평가

**개인적으로 학습용 구현에서는 다음 순서를 추천한다.**
1. LLM Grader로 문서별 `Relevant / Irrelevant` 판정 구현
2. Conditional Edge로 `Correct / Ambiguous / Incorrect` 분기
3. Rewrite와 Web Search를 연결하여 검색 보정 구현
4. Cross-Encoder Reranker를 추가하여 검색 품질 개선

이렇게 구현하면 Corrective RAG의 핵심인 **검색 → 평가 → 보정 → 재검색 → 생성** 흐름을 LangGraph로 직접 경험할 수 있다.

참고 자료:
- [Microsoft - RAG LLM Evaluation](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-llm-evaluation-phase?utm_source=chatgpt.com)
- [Corrective Retrieval Augmented Generation (CRAG)](https://arxiv.org/abs/2401.15884?utm_source=chatgpt.com)
- [Cohere - RAG Evaluation](https://docs.cohere.com/page/rag-evaluation-deep-dive?utm_source=chatgpt.com)