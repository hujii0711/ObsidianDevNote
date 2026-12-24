
# LangGraph HITL (Human-in-the-Loop) 구현 방법  
  
## 1. HITL 개념  
  
LangGraph에서 HITL(Human-in-the-Loop)은 AI Agent의 실행 과정에 사람의 판단이나 승인을 개입시키는 구조다.  
  
예를 들어 AI Agent가 이메일을 발송하거나, 파일을 삭제하거나, SQL 데이터를 수정하려고 할 때 실제 작업을 실행하기 전에 사람에게 확인을 요청할 수 있다.  
  
LangGraph에서는 HITL을 여러 가지 방식으로 구현할 수 있다.  
  
1. `interrupt()`를 이용한 동적 중단 및 재개  
2. `interrupt_before`를 이용한 노드 실행 전 중단  
3. `interrupt_after`를 이용한 노드 실행 후 중단  
4. Conditional Edge를 이용한 승인 및 거절 분기  
5. `HumanInTheLoopMiddleware`를 이용한 Tool 실행 승인  
6. 사용자 입력 요청을 이용한 대화형 Workflow  
  
이 중 핵심 메커니즘은 `interrupt()`이며, 나머지는 실행 흐름을 제어하는 다른 방법 또는 이를 편리하게 사용하는 추상화다.  
  
---  
  
# 2. HITL 기본 동작 원리  
  
HITL의 기본적인 흐름은 다음과 같다.  
  
```text  
사용자 요청  
↓  
AI Agent 실행  
↓  
작업 분석 및 실행 요청 생성  
↓  
HITL 승인 확인  
↓  
interrupt()  
↓  
[그래프 실행 중단]  
↓  
사용자 승인 / 거절  
↓  
Command(resume=...)  
↓  
그래프 실행 재개  
↓  
승인 여부에 따른 작업 처리  
```  
  
HITL에서 중요한 개념은 다음 세 가지다.  
  
| 구성요소                  | 역할                    |
| --------------------- | --------------------- |
| `interrupt()`         | 그래프 실행 중단 및 사람의 입력 요청 |
| `Command(resume=...)` | 사람의 입력을 전달하고 그래프 재개   |
| `Checkpointer`        | 중단된 그래프 상태 저장 및 복원    |
  
특히 `interrupt()`를 사용하는 HITL에서는 Checkpointer와 `thread_id`가 필요하다.  
  
---  
  
# 3. 방법 ① interrupt()를 이용한 동적 중단  
  
가장 기본적인 HITL 구현 방식이다.  
  
`interrupt()`는 그래프가 실행되는 도중 특정 위치에서 실행을 중단하고 외부의 사용자 입력을 기다리도록 한다.  
  
## 3-1. 동작 구조  
  
```text  
사용자 요청  
↓  
AI 작업 분석  
↓  
승인 요청 Node  
↓  
interrupt()  
↓  
[그래프 실행 중단]  
↓  
사용자 승인 / 거절  
↓  
Command(resume=...)  
↓  
그래프 실행 재개  
↓  
승인 여부에 따른 작업 처리  
```  
  
## 3-2. 구현 예제  
  
```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

class AgentState(TypedDict):
    task: str
    approved: bool
    result: str

# 승인 요청 Node
def approval_node(state: AgentState):

    # 사용자에게 승인 요청
    user_response = interrupt({
        "question": "이 작업을 실행하시겠습니까?",
        "task": state["task"],
        "options": ["approve", "reject"]
    })

    return {
        "approved": user_response == "approve"
    }

# 작업 실행 Node
def execute_node(state: AgentState):

    if not state["approved"]:
        return {"result": "작업이 거절되었습니다."}

    return {"result": "작업을 실행했습니다."}

# Graph 구성
builder = StateGraph(AgentState)

builder.add_node("approval", approval_node)
builder.add_node("execute", execute_node)

builder.add_edge(START, "approval")
builder.add_edge("approval", "execute")
builder.add_edge("execute", END)

# Checkpointer
checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "hitl-001"
    }
}

# 1. 최초 실행
result = graph.invoke(
    {
        "task": "이메일 발송",
        "approved": False,
        "result": ""
    },
    config=config
)

# interrupt 발생 시 사용자에게 전달할 정보
print(result["__interrupt__"])

# 2. 사용자 승인 후 재개
result = graph.invoke(
    Command(resume="approve"),
    config=config
)

print(result["result"])
```
  
## 3-3. 핵심 API  
  
| API                     | 역할                  |
| ----------------------- | ------------------- |
| `interrupt(value)`      | 사용자 입력을 요청하면서 실행 중단 |
| `Command(resume=value)` | 중단된 실행에 사용자 응답 전달   |
| `InMemorySaver()`       | 중단된 상태 저장           |
| `thread_id`             | 중단된 작업 식별           |
  
## 3-4. 특징  
  
- 승인뿐 아니라 사용자의 추가 정보 입력도 받을 수 있다.  
- 사용자 응답에 따라 서로 다른 작업을 수행할 수 있다.  
- 중단된 지점부터 그래프 실행을 재개할 수 있다.  
  
## 3-5. 활용 사례  
  
- 이메일 발송 승인  
- 파일 삭제 승인  
- SQL UPDATE 실행 승인  
- AI Agent가 판단하기 어려운 사항에 대한 사용자 확인  
- 보고서 생성 전 사용자 추가 정보 요청  
  
---  
  
# 4. 방법 ② interrupt_before를 이용한 노드 실행 전 중단  
  
`interrupt_before`는 특정 Node가 실행되기 직전에 그래프를 일시 중단하는 방식이다.  
  
`interrupt()`와 달리 Node 내부에 중단 코드를 작성하지 않고 그래프를 컴파일할 때 중단 지점을 지정한다.  
  
## 4-1. 동작 구조  
  
```text  
START  
↓  
분석 Node  
↓  
실행 Node  
╳ ← interrupt_before  
↓  
사용자 확인  
↓  
실행 재개  
↓  
실행 Node  
↓  
END  
```  
  
## 4-2. 구현 예제  
  
```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

def analyze(state):
    print("작업 분석")
    return {"result": "분석 완료"}

def execute(state):
    print("실제 작업 실행")
    return {"result": "실행 완료"}

builder = StateGraph(dict)

builder.add_node("analyze", analyze)
builder.add_node("execute", execute)

builder.add_edge(START, "analyze")
builder.add_edge("analyze", "execute")
builder.add_edge("execute", END)

graph = builder.compile(
    checkpointer=InMemorySaver(),
    interrupt_before=["execute"]
)

config = {
    "configurable": {
        "thread_id": "hitl-002"
    }
}

# 1. 실행: execute 직전에 중단
result = graph.invoke(
    {"result": ""},
    config=config
)

print(result)

# 2. 사용자 확인 후 재개
result = graph.invoke(
    None,
    config=config
)

print(result)
```
  
## 4-3. 특징  
  
- 특정 Node의 실행 직전에 중단할 수 있다.  
- Node 내부 코드를 수정하지 않아도 된다.  
- `invoke(None, config)`로 중단된 그래프를 재개한다.  
- 승인 여부에 따른 별도 분기 처리는 직접 구현해야 한다.  
  
**주의:** `interrupt_before`는 고정된 실행 지점을 지정하는 Static Interrupt다. 실제 운영 환경의 승인·거절·수정 Workflow에는 동적 `interrupt()`를 사용하는 것이 권장된다.  
  
Static Interrupt는 디버깅과 테스트에 적합하다.  
  
---  
  
# 5. 방법 ③ interrupt_after를 이용한 노드 실행 후 중단  
  
`interrupt_after`는 특정 Node의 실행이 완료된 직후 그래프를 중단하는 방식이다.  
  
예를 들어 AI가 보고서를 생성한 다음, 사용자에게 결과를 검토하도록 할 수 있다.  
  
## 5-1. 동작 구조  
  
```text  
START  
↓  
AI 보고서 생성  
↓  
interrupt_after  
╳  
↓  
사용자 검토  
↓  
실행 재개  
↓  
보고서 저장  
↓  
END  
```  
  
## 5-2. 구현 예제  
  
```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

def generate_report(state):
    print("보고서 생성")
    return {"report": "2026년 분석 보고서"}

def save_report(state):
    print("보고서 저장")
    return {"saved": True}

builder = StateGraph(dict)

builder.add_node("generate", generate_report)
builder.add_node("save", save_report)

builder.add_edge(START, "generate")
builder.add_edge("generate", "save")
builder.add_edge("save", END)

graph = builder.compile(
    checkpointer=InMemorySaver(),
    interrupt_after=["generate"]
)

config = {
    "configurable": {
        "thread_id": "hitl-003"
    }
}

# 1. 보고서 생성 후 중단
result = graph.invoke(
    {},
    config=config
)

print(result["report"])

# 2. 사용자 검토 후 재개
result = graph.invoke(
    None,
    config=config
)

print(result["saved"])
```
  
## 5-3. 특징  
  
- AI의 작업 결과를 먼저 생성할 수 있다.  
- 생성된 결과를 사람이 검토한 후 다음 단계로 진행할 수 있다.  
- 승인 여부에 따라 결과를 수정하거나 취소하려면 별도 로직이 필요하다.  
  
## 5-4. interrupt_before와 interrupt_after 비교  
  
| 구분    | interrupt_before | interrupt_after |
| ----- | ---------------- | --------------- |
| 중단 시점 | Node 실행 전        | Node 실행 후       |
| 주요 목적 | 실행 전 확인          | 실행 결과 검토        |
| 상태    | 해당 Node 미실행      | 해당 Node 실행 완료   |
| 재개    | 중단된 Node부터       | 다음 Node부터       |
| 적합 사례 | 작업 실행 승인         | 보고서 검토          |
  
---  
  
# 6. 방법 ④ Conditional Edge를 이용한 승인 및 거절 분기  
  
사용자의 승인 결과에 따라 그래프 실행 경로를 다르게 구성하는 방법이다.  
  
엄밀하게 말하면 Conditional Edge 자체는 HITL 기능이 아니다. 사람의 판단 결과를 State에 반영하고, 이를 바탕으로 그래프를 분기하는 구조다.  
  
## 6-1. 동작 구조  
  
```text  
사용자 요청  
↓  
승인 요청 Node  
↓  
interrupt()  
↓  
사용자 판단  
↓  
Conditional Edge  
↙ ↘  
승인 거절  
↓ ↓  
작업 실행 작업 취소  
↓ ↓  
END END  
```  
  
## 6-2. 구현 예제  
  
```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import InMemorySaver

class AgentState(TypedDict):
    task: str
    approved: bool
    result: str

def approval_node(state: AgentState):

    response = interrupt({
        "question": "작업을 승인하시겠습니까?",
        "task": state["task"]
    })

    return {
        "approved": response == "approve"
    }

def route_after_approval(
    state: AgentState
) -> Literal["execute", "reject"]:

    if state["approved"]:
        return "execute"

    return "reject"

def execute_node(state: AgentState):
    return {
        "result": "작업 실행 완료"
    }

def reject_node(state: AgentState):
    return {
        "result": "작업이 거절되었습니다."
    }

builder = StateGraph(AgentState)

builder.add_node("approval", approval_node)
builder.add_node("execute", execute_node)
builder.add_node("reject", reject_node)

builder.add_edge(START, "approval")

builder.add_conditional_edges(
    "approval",
    route_after_approval,
    {
        "execute": "execute",
        "reject": "reject"
    }
)

builder.add_edge("execute", END)
builder.add_edge("reject", END)

graph = builder.compile(
    checkpointer=InMemorySaver()
)
```
  
사용자 승인 후 재개하는 부분은 다음과 같다.  
  
```python
from langgraph.types import Command

config = {
    "configurable": {
        "thread_id": "hitl-004"
    }
}

# 최초 실행
result = graph.invoke(
    {
        "task": "파일 삭제",
        "approved": False,
        "result": ""
    },
    config=config
)

# 승인
result = graph.invoke(
    Command(resume="approve"),
    config=config
)

print(result["result"])
```
  
## 6-3. 특징  
  
- 승인과 거절에 따른 실행 경로를 명확하게 분리할 수 있다.  
- 승인 이후 여러 작업을 연결할 수 있다.  
- 거절뿐 아니라 재검토, 수정, 재승인 등의 흐름도 구현할 수 있다.  
- 실제 업무 자동화 Workflow에 적합하다.  
  
이 방식은 `interrupt()`와 Conditional Edge를 결합하는 패턴이다.  
  
---  
  
# 7. 방법 ⑤ HumanInTheLoopMiddleware를 이용한 Tool 승인  
  
Agent 기반 서비스에서 유용한 HITL 구현 방식이다.  
  
앞의 방법들은 StateGraph에서 직접 승인 흐름을 구성하는 방식이다.  
  
그런데 실제 AI Agent에서는 LLM이 여러 Tool 중 하나를 선택해서 실행하는 경우가 많다.  
  
예를 들어 다음과 같다.  
  
- `search_web`: 웹 검색  
- `read_file`: 파일 읽기  
- `write_file`: 파일 작성  
- `delete_file`: 파일 삭제  
- `send_email`: 이메일 발송  
  
이때 모든 Tool에 승인 절차를 넣는 것은 비효율적이다.  
  
`HumanInTheLoopMiddleware`를 사용하면 특정 Tool에 대해서만 사람의 승인을 요청할 수 있다.  
  
## 7-1. 동작 구조  
  
```text  
사용자 요청  
↓  
LLM Agent  
↓  
Tool 선택 및 실행 요청 생성  
↓  
┌──────────────────────────────┐  
│ read_file │  
│ 승인 없이 자동 실행 │  
├──────────────────────────────┤  
│ delete_file │  
│ 사용자 승인 필요 │  
├──────────────────────────────┤  
│ send_email │  
│ 사용자 승인 및 수정 가능 │  
└──────────────────────────────┘  
↓  
Human Review  
↓  
승인 / 수정 / 거절  
↓  
Tool 실행 및 Agent 재개  
```  
  
## 7-2. 구현 예제  
  
LangChain의 `create_agent`와 `HumanInTheLoopMiddleware`를 이용한다.  
  
```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool

from langgraph.checkpoint.memory import InMemorySaver

@tool
def read_file(path: str) -> str:
    """파일 읽기"""
    return f"{path} 파일 내용"

@tool
def delete_file(path: str) -> str:
    """파일 삭제"""
    return f"{path} 파일 삭제 완료"

@tool
def send_email(to: str, body: str) -> str:
    """이메일 발송"""
    return f"{to} 이메일 발송 완료"

# Checkpointer
checkpointer = InMemorySaver()

# Agent
agent = create_agent(
    model="모델명",
    tools=[
        read_file,
        delete_file,
        send_email
    ],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "read_file": False,
                "delete_file": True,
                "send_email": {
                    "allowed_decisions": [
                        "approve",
                        "reject"
                    ]
                }
            }
        )
    ],
    checkpointer=checkpointer
)
``` 
  
## 7-3. Tool별 승인 설정  
  
| Tool          | 승인 설정               | 동작                 |
| ------------- | ------------------- | ------------------ |
| `read_file`   | `False`             | 자동 실행              |
| `delete_file` | `True`              | 승인, 수정, 거절 등 기본 동작 |
| `send_email`  | `allowed_decisions` | 승인 또는 거절만 허용       |
  
## 7-4. 승인 처리 및 재개  
  
```python
from langgraph.types import Command

config = {
    "configurable": {
        "thread_id": "hitl-005"
    }
}

# Agent 실행
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "temp.txt 파일을 삭제해 줘."
            }
        ]
    },
    config=config
)

# Interrupt 확인
if result.get("__interrupt__"):

    interrupt_value = result["__interrupt__"][0].value

    print(interrupt_value["action_requests"])

    # 사용자 승인
    decisions = [
        {"type": "approve"}
    ]

    # Agent 재개
    result = agent.invoke(
        Command(
            resume={
                "decisions": decisions
            }
        ),
        config=config
    )
```
  
## 7-5. Middleware의 주요 승인 유형  
  
| 유형 | 의미 | 예시 |  
|---|---|---|  
| `approve` | 원래 요청대로 실행 | 이메일 발송 승인 |  
| `edit` | Tool 인자 수정 후 실행 | 이메일 수신자 변경 |  
| `reject` | Tool 실행 거절 | 파일 삭제 거절 |  
| `respond` | Tool을 실행하지 않고 사람의 응답을 결과로 전달 | 사용자에게 추가 정보 요청 |  
  
특히 `edit`는 Tool의 실행 인자를 수정할 수 있다는 점에서 유용하다.  
  
예를 들어 AI가 다음과 같이 이메일 발송을 요청했다고 가정한다.  
  
```python  
{  
	"name": "send_email",  
	"args": {  
		"to": "user1@example.com",  
		"body": "회의 일정 안내"  
	}  
}  
```  
  
사용자가 수신자를 수정하면 변경된 인자를 사용하여 Tool을 실행할 수 있다.  
  
`respond`는 일반적인 실행 거절과 다르다. 부작용이 있는 Tool을 거절할 때는 `reject`를 사용해야 한다.  
  
---  
  
# 8. 방법 ⑥ 사용자 입력 요청 Tool을 직접 구현  
  
HITL을 반드시 승인에만 사용할 필요는 없다.  
  
AI Agent가 작업을 진행하는 도중 사용자에게 추가 정보를 요청하는 것도 HITL의 한 형태다.  
  
## 8-1. 동작 구조  
  
```text  
사용자: 항공권을 예약해 줘.  
  
AI Agent:  
목적지가 어디인가요?  
↓  
interrupt()  
↓  
사용자: 일본 도쿄  
↓  
그래프 재개  
↓  
AI Agent:  
출발 날짜는 언제인가요?  
↓  
interrupt()  
↓  
사용자: 2027년 1월 10일  
↓  
그래프 재개  
↓  
항공권 검색  
```  
  
## 8-2. 구현 예제  
  
```python  
from langgraph.types import interrupt  
  
def ask_user_node(state):  
  
destination = interrupt({  
	"type": "user_input",  
	"question": "목적지를 입력해 주세요."  
})  
  
return {  
	"destination": destination  
}  
```  
  
사용자가 응답하면 다음과 같이 재개한다.  
  
```python  
from langgraph.types import Command  
  
result = graph.invoke(  
	Command(resume="일본 도쿄"),  
	config=config  
)  
```  
  
## 8-3. 활용 사례  
  
- 사용자에게 누락된 정보 요청  
- Agent가 판단하기 어려운 사항 확인  
- 작업 조건 추가 입력  
- 여러 단계의 대화형 Workflow 구현  
  
**주의:** `interrupt()`를 호출한 Node는 재개할 때 처음부터 다시 실행된다. 따라서 `interrupt()` 앞에 이메일 발송이나 데이터 삭제 같은 부작용을 발생시키는 코드를 배치하지 않는 것이 중요하다.  
  
---  
  
# 9. HITL 구현 방법 전체 비교  
  
| 구현 방법              | 주요 API                     | 구현 특징               | 추천 용도            |
| ------------------ | -------------------------- | ------------------- | ---------------- |
| 동적 중단              | `interrupt()`              | 원하는 위치에서 중단         | 일반적인 HITL        |
| 노드 실행 전 중단         | `interrupt_before`         | 특정 Node 실행 전 정지     | 디버깅 및 테스트        |
| 노드 실행 후 중단         | `interrupt_after`          | 특정 Node 실행 후 정지     | 디버깅 및 테스트        |
| 조건부 분기             | `add_conditional_edges()`  | 승인 여부에 따른 경로 선택     | 복잡한 승인 Workflow  |
| Tool 승인 Middleware | `HumanInTheLoopMiddleware` | 특정 Tool 호출을 자동으로 검토 | AI Agent Tool 보호 |
| 사용자 입력 요청          | `interrupt()`              | 추가 정보 및 판단 요청       | 대화형 Agent        |
  
참고로 ②와 ③은 Static Interrupt이므로 실제 업무용 HITL의 주력 구현 방식으로 권장하지 않는다. ④는 독립적인 중단 기능이 아니라 승인 결과에 따른 분기 설계다.  
  
---  
  
# 10. 실무에서의 HITL 아키텍처  
  
실제 서비스에서는 LangGraph와 Frontend를 연결해야 한다.  
  
예를 들어 React + FastAPI + LangGraph를 사용한다면 다음과 같은 구조를 만들 수 있다.  
  
```text  
┌──────────────────────────────┐  
│ React Frontend │  
│ │  
│ 채팅 UI / 승인 버튼 / 수정 폼 │  
└──────────────┬───────────────┘  
│  
HTTP / SSE  
│  
┌──────────────▼───────────────┐  
│ FastAPI Backend │  
│ │  
│ 요청 접수 / 승인 응답 │  
│ Thread 관리 │  
└──────────────┬───────────────┘  
│  
┌──────────────▼───────────────┐  
│ LangGraph │  
│ │  
│ Agent / Tool │  
│ HITL Middleware / interrupt │  
└──────────────┬───────────────┘  
│  
┌──────────────▼───────────────┐  
│ PostgreSQL Checkpointer │  
│ │  
│ 중단된 실행 상태 및 Thread │  
└──────────────────────────────┘  
```  
  
## 10-1. 실제 실행 과정  
  
1. React에서 사용자 요청을 전달한다.  
2. FastAPI가 LangGraph를 실행한다.  
3. LangGraph에서 `interrupt()`가 발생한다.  
4. FastAPI가 `__interrupt__` 정보를 반환한다.  
5. React에서 승인·거절·수정 UI를 표시한다.  
6. 사용자가 승인 버튼을 누른다.  
7. FastAPI가 `Command(resume=...)`를 이용하여 그래프를 재개한다.  
8. LangGraph가 남은 작업을 실행한다.  
  
## 10-2. 실서비스에서 추가 고려사항  
  
- 승인 대기 중인 Thread와 사용자를 연결해야 한다.  
- 승인 요청에 대한 사용자 권한 검증이 필요하다.  
- 중복 승인 및 중복 Tool 실행을 방지해야 한다.  
- 승인 대기 시간 초과에 대한 처리가 필요하다.  
- Checkpointer의 영속 저장 및 복구 정책이 필요하다.  
- 외부 시스템에 부작용을 발생시키는 Tool은 멱등성 및 실행 이력 관리가 필요하다.  
  
---  
  
# 11. 학습 및 구현 추천 순서  
  
| 순서  | 학습 주제                      | 학습 목표         |
| --- | -------------------------- | ------------- |
| 1   | `interrupt()`              | 중단 및 재개 원리 이해 |
| 2   | `Command(resume=...)`      | 사용자 입력 전달     |
| 3   | Checkpointer               | 중단 상태 영속화     |
| 4   | Conditional Edge           | 승인 및 거절 분기    |
| 5   | 사용자 입력 요청                  | 다단계 대화 구현     |
| 6   | `HumanInTheLoopMiddleware` | Tool 실행 승인    |
| 7   | React + FastAPI 연동         | 실제 승인 UI 구현   |
| 8   | PostgreSQL 적용              | 서비스 운영 구조 구현  |
  
---  
  
# 12. 핵심 정리  
  
- `interrupt()`는 그래프 실행을 중단하고 사람의 판단을 기다리는 핵심 기능이다.  
- `Command(resume=...)`는 사람의 응답을 전달하고 그래프를 재개한다.  
- `Checkpointer`는 중단된 상태를 보존한다.  
- `Conditional Edge`는 승인 결과에 따라 실행 경로를 결정한다.  
- `HumanInTheLoopMiddleware`는 LLM이 선택한 특정 Tool의 실행을 자동으로 승인 절차에 연결한다.  
  
## 추천 학습 순서  
  
개인적으로 학습용 프로젝트에서는 다음 순서로 구현하는 것을 추천한다.  
  
1. `interrupt()`를 이용한 승인 및 재개  
2. Conditional Edge를 이용한 승인 및 거절 분기  
3. `HumanInTheLoopMiddleware`를 이용한 Tool 실행 승인  
  
이 세 가지를 이해하면 대부분의 AI Agent 승인 및 사용자 개입 구조를 설계할 수 있다.  
  
---  
  
# 13. 공식 문서  
  
- [LangGraph - Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)  
- [LangGraph - Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)  
- [LangChain - Middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)  
- [Human-in-the-loop - Tool 승인 및 수정](https://docs.langchain.com/oss/python/langchain/human-in-the-loop)  
  