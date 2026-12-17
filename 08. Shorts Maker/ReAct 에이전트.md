
**ReAct 에이전트는 "생각하고 → 도구를 써 보고 → 결과를 보고 다시 생각하는" 과정을 답이 나올 때까지 반복하는 에이전트**입니다. 이름은 **Re**asoning(추론) + **Act**ing(행동)에서 왔습니다. (프론트엔드의 React와는 관계없습니다.)

## 왜 필요한가

"지금 서울 날씨에 맞는 옷 추천해줘"라고 물으면:

- **LLM 단독:** 오늘 날씨를 모르니 지어내거나 "알 수 없습니다"라고 답합니다.
- **ReAct 에이전트:** 날씨 도구로 조회한 뒤, 그 결과를 보고 추천합니다.

## 동작 과정

```
사용자: "지금 서울 날씨에 맞는 옷 추천해줘"

① 생각 (Reason)   날씨를 모르네. 먼저 조회해야겠다.
② 행동 (Act)      get_weather("서울") 호출
③ 관찰 (Observe)  "영하 5도, 눈"
④ 생각 (Reason)   이제 정보가 충분하다.
⑤ 답변            "영하 5도에 눈이 와요. 패딩과 방수 신발을 추천해요."
```

③ 이후에 정보가 더 필요하면 ①로 돌아가 다른 도구를 또 씁니다.

## LangGraph로 보면

노드 2개짜리 반복 구조입니다.

```
            ┌──────────────────────┐
            ▼                      │
START ──> model ── 도구 필요? ──> tools
          (생각)      예          (행동)
            │
            │ 아니오
            ▼
           END
```

- **`model` 노드:** LLM이 "도구를 쓸지, 바로 답할지" 결정합니다.
- **`tools` 노드:** LLM이 고른 함수를 **실제로 실행**합니다. LLM은 "이 함수를 불러줘"라고 요청만 합니다.
- **반복 종료:** LLM이 도구 호출 없이 답변하면 끝납니다.

## 코드로 보면

```python
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def get_weather(city: str) -> str:
    """도시의 현재 날씨를 조회합니다."""   # LLM이 이 설명을 읽고 쓸지 판단
    return f"{city}: 영하 5도, 눈"


# 위 그림의 반복 구조를 알아서 만들어 줌
agent = create_agent(model=llm, tools=[get_weather])

result = agent.invoke(
    {"messages": [{"role": "user", "content": "지금 서울 날씨에 맞는 옷 추천해줘"}]}
)
print(result["messages"][-1].content)
```

예전 자료에서는 `langgraph.prebuilt.create_react_agent`로 나오는데, 지금은 `langchain.agents.create_agent`를 권장합니다.

## 워크플로와의 차이

| | 일반 워크플로 | ReAct 에이전트 |
|---|---|---|
| 다음 단계를 누가 정하나 | **개발자** (미리 고정) | **LLM** (실행 중에 결정) |
| 실행 횟수 | 정해져 있음 | 상황마다 다름 |
| 예 | `stream/ex01.py`의 대본 → 제목 | 검색해 보고 부족하면 또 검색 |
| 장점 | 예측 가능, 저렴 | 유연함 |
| 단점 | 예상 못 한 질문에 약함 | 느리고, 비용이 더 들고, 헤맬 수 있음 |

## 기억할 것 세 가지

1. **LLM이 두뇌, 도구가 손발입니다.**
2. **도구의 docstring이 중요합니다.** LLM은 그 설명을 보고 어떤 도구를 쓸지 고릅니다.
3. **무한 반복할 수 있습니다.** LangGraph는 `recursion_limit` 설정으로 최대 단계 수를 제한합니다.

---

**`create_agent`가 속에서 "되돌아가는 화살표"가 있는 그래프를 만들기 때문입니다.**

그 한 줄은 대략 아래 코드와 같습니다 ([ex02.py](edu/reAct/ex02.py)에 있는 코드입니다).

```python
builder = StateGraph(MessagesState)
builder.add_node("model", call_model)   # 생각
builder.add_node("tools", tool_node)    # 행동

builder.add_edge(START, "model")
builder.add_conditional_edges("model", should_continue, ["tools", END])  # 계속할까?
builder.add_edge("tools", "model")      # ★ 이 줄 때문에 반복이 됨

agent = builder.compile()
```

## 두 가지가 합쳐져서 루프가 됩니다

**1. 되돌아가는 엣지:** 도구를 실행하고 나면 무조건 `model`로 돌아갑니다.
```python
builder.add_edge("tools", "model")
```

**2. 조건부 엣지:** `model`이 끝날 때마다 계속할지 끝낼지 정합니다.
```python
if last_message.tool_calls:  # 도구를 더 쓰겠다
    return "tools"           # → 한 바퀴 더
return END                   # 답을 냈다 → 탈출
```

파이썬으로 바꾸면 결국 이것입니다.

```python
while True:
    response = llm(messages)              # 생각
    messages.append(response)

    if not response.tool_calls:           # 도구 요청이 없으면
        break                             # 루프 종료

    result = run_tool(response.tool_calls)  # 행동
    messages.append(result)                 # 관찰 → 다시 맨 위로
```

## 실제로 도는 모습 (ex03)

```
1바퀴  생각: 날씨를 모르네     → 행동: get_weather  → 관찰: 영하 5도
2바퀴  생각: 재고를 모르네     → 행동: check_stock  → 관찰: 패딩 3벌
3바퀴  생각: 이제 다 알았다    → 도구 요청 없음     → END
```

몇 바퀴 돌지는 코드에 적혀 있지 않습니다. **LLM이 도구 요청을 그만할 때까지** 돕니다. 그래서 `for`가 아니라 `while`에 가깝고, 무한 반복을 막는 `recursion_limit`이 필요합니다.


---

**네, 모르는 것을 해결해 줄 도구가 있으면 그 도구를 고릅니다.** 다만 "찾는다"기보다 **미리 받은 목록에서 고르는** 것입니다.

## LLM은 질문과 함께 도구 목록을 받습니다

```
질문: "서울 날씨에 맞는 옷, 재고 있어?"

쓸 수 있는 도구:
  1. get_weather(city)  - 도시의 현재 날씨를 조회합니다.
  2. check_stock(item)  - 쇼핑몰에 있는 상품의 재고 수량을 조회합니다.
```

그리고 이렇게 판단합니다.

```
"날씨를 모르네"   → 설명에 '날씨 조회'가 있는 get_weather를 쓰자
"재고를 모르네"   → 설명에 '재고 조회'가 있는 check_stock을 쓰자
"이제 다 알았다"  → 도구 없이 답변하자
```

이 설명 문구가 함수의 **docstring**입니다. 그래서 docstring을 잘 써야 LLM이 도구를 잘 고릅니다.

## 경우별로 보면

| 질문 | LLM의 판단 | 결과 |
|---|---|---|
| "대한민국 수도는?" | 이미 아는 내용 | 도구 없이 바로 답변 |
| "지금 서울 날씨는?" | 모름 + 맞는 도구 있음 | `get_weather` 호출 |
| "내일 비행기 표 예약해줘" | 모름 + **맞는 도구 없음** | "할 수 없습니다"라고 답변 (가끔 지어내기도 함) |

## 역할 구분

- **LLM:** 어떤 도구를, 어떤 값으로 쓸지 **고릅니다.** (`get_weather`, `city="서울"`)
- **LangGraph의 `tools` 노드:** 고른 함수를 **실제로 실행합니다.**
- **개발자:** 도구를 **만들어서 목록에 넣어 둡니다.** 목록에 없는 도구는 LLM이 쓸 수 없습니다.

참고로 만들어 드린 예제의 `FakeLLM`은 이 판단을 하지 않고 `steps`에 적힌 순서대로 부릅니다. 스스로 고르는 모습은 진짜 LLM을 연결해야 볼 수 있습니다.


---


**네, LLM이 알아서 판단합니다.** "모르면 도구를 써라" 같은 if문을 개발자가 짜는 게 아닙니다.

## 무엇을 누가 하나

| 할 일                       | 누가                           |
| ------------------------- | ---------------------------- |
| 도구를 쓸지 말지                 | **LLM**                      |
| 어떤 도구를 쓸지                 | **LLM**                      |
| 인자에 무엇을 넣을지 (`city="서울"`) | **LLM**                      |
| 함수를 실제로 실행                | `tools` 노드                   |
| 도구 요청이 있는지 확인하고 분기        | LangGraph (`if tool_calls:`) |

## LLM의 응답은 둘 중 하나입니다

**도구가 필요하다고 판단하면**
```python
AIMessage(
    content="",
    tool_calls=[{"name": "get_weather", "args": {"city": "서울"}}],
)
```

**필요 없다고 판단하면**
```python
AIMessage(
    content="대한민국의 수도는 서울입니다.",
    tool_calls=[],
)
```

LangGraph는 `tool_calls`가 **비어 있는지만 봅니다.** 질문 내용은 읽지 않습니다.

## 어떻게 판단할 수 있나

1. LLM은 **도구 호출 형식으로 답하도록 훈련**되어 있습니다.
2. 질문, 도구 이름, docstring, 인자 정보를 함께 읽고 **"이 질문에는 이 도구가 맞겠다"를 추론**합니다.

## 판단이 항상 맞지는 않습니다

- 도구를 써야 하는데 **안 쓰고 지어내기**
- 필요 없는데 **도구를 부르기**
- **엉뚱한 도구**를 고르거나 인자를 틀리기

그래서 개발자는 이렇게 도와줍니다.

```python
@tool
def get_weather(city: str) -> str:
    """도시의 현재 날씨를 조회합니다.
    날씨, 기온, 비, 눈에 관한 질문에 사용하세요."""   # ① 언제 쓰는지 설명


agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="실시간 정보는 추측하지 말고 반드시 도구로 조회하세요.",  # ② 규칙을 지시
)
```

요약하면 **판단은 LLM, 실행은 코드**이고, 개발자는 docstring과 system prompt로 LLM이 잘 판단하도록 돕습니다.
