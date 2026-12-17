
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