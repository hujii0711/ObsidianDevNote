
# Python 백엔드 아키텍처 이해를 위한 학습 로드맵

## 1. 학습 목표

제시한 코드를 제대로 이해하려면 단순히 파이썬 문법이나 `threading` 사용법만 학습해서는 부족합니다.
이 구조는 **FastAPI + 멀티스레딩 + 작업 관리(Job Registry) + 이벤트 기반 통신 + 플러그인형 러너 구조 + LangGraph**가 결합된 비동기 작업 처리 아키텍처입니다.
특히 전체 구조를 보면 Python 백엔드 개발에서 중급 이상의 아키텍처를 이해하는 데 필요한 주요 개념들이 상당수 포함되어 있습니다.
제가 추천하는 학습 방향은 실제 코드의 실행 흐름을 따라가면서 다음 순서로 공부하는 것입니다.

## 2. 전체 학습 영역

1. Python 객체지향 프로그래밍
클래스, 상속, 인터페이스, 의존성 주입

2. Python 함수와 Callable

3. Python 동시성 프로그래밍
Thread, Lock, Event, Queue, ThreadPoolExecutor

4. Python 비동기 프로그래밍(asyncio)
asyncio, Coroutine, Event Loop, Future

5. FastAPI 백엔드 아키텍처
Router, Dependency Injection, Middleware, Lifespan

6. 작업 관리 시스템(Job Management)
JobRegistry, JobExecutor

7. Queue 및 이벤트 기반 프로그래밍
Queue, Pub/Sub

8. SSE(Server-Sent Events)
SSE

9. 소프트웨어 설계 패턴(Design Patterns
Registry, Strategy, Factory, Callback, Context

10. LangGraph 및 AI 에이전트
StateGraph, Node, Edge, Conditional Edge, Streaming

## 3. 세부 학습 내용

### 3.1 Python 객체지향 프로그래밍(OOP)

우선 코드에 등장하는 클래스와 객체의 관계를 이해해야 합니다.
```python
class ThreadJobExecutor:

    def __init__(self, execute):
        self.execute = execute

    def submit(self, request, token, on_finish):
        ...
```

| 학습 주제 | 이해해야 할 내용 |
|---|---|
| Class / Object | 클래스와 객체의 차이 |
| Constructor | `__init__()` |
| Instance Variable | `self.execute`와 같은 인스턴스 변수 |
| Method | 인스턴스 메서드 |
| Inheritance | 클래스 상속 |
| Encapsulation | 데이터와 기능의 캡슐화 |
| Composition | 객체 내부에 다른 객체 포함 |
| Dataclass | 데이터 전달 객체 구현 |
| Type Hint | 타입 선언 및 검증 |

핵심 이해 사항:
- `self.executor`: 객체가 보유한 다른 객체
- `self.execute`: 객체가 보유한 함수
- `JobRequest`: 작업 정보를 담는 데이터 객체

학습 목표: JobRegistry와 ThreadJobExecutor가 각각 어떤 책임을 갖고 어떻게 연결되는지 이해한다.

### 3.2 Python 함수와 Callable

함수를 변수처럼 전달하고 다른 함수의 인자로 사용하는 개념이다.
```python
JobRegistry(
    ThreadJobExecutor(execute)
)
```
여기서 `execute`는 함수를 실행한 결과가 아니라 함수 자체를 전달하고 있습니다.
이런 개념을 함수의 일급 객체(First-Class Object)라고 합니다.

| 주제                    | 설명               |
| --------------------- | ---------------- |
| First-Class Function  | 함수를 변수처럼 취급      |
| Higher-Order Function | 함수를 인자로 전달하거나 반환 |
| Callback              | 작업 완료 후 호출되는 함수  |
| Lambda                | 익명 함수            |
| Closure               | 외부 변수를 기억하는 함수   |
| Callable              | 함수처럼 호출할 수 있는 객체 |
| Decorator             | 함수의 동작을 확장하는 구조  |

```python
def execute(request):
    print("작업 실행:", request)

def submit(callback, request):
    callback(request)

submit(execute, "JOB-001")
```
이것을 이해하면 `self.execute(request)`가 어떤 의미인지 자연스럽게 이해할 수 있습니다.

### 3.3 Python Thread 프로그래밍
```python
thread = threading.Thread(
    target=work,
    name=f"shorts-{job_id}",
    daemon=True
)

thread.start()
```

| 주제 | 설명 |
|---|---|
| Thread | 쓰레드 생성 및 실행 |
| start() | 쓰레드 시작 |
| join() | 쓰레드 종료 대기 |
| Daemon Thread | 데몬 쓰레드 |
| Lock | 공유 자원 보호 |
| RLock | 재진입 가능한 Lock |
| Event | 쓰레드 간 신호 전달 |
| Queue | 쓰레드 간 데이터 전달 |
| ThreadPoolExecutor | 쓰레드 풀 관리 |
| Exception Handling | 쓰레드 내부 예외 처리 |

특히 이번 프로젝트에서는 단순히 쓰레드를 실행하는 것보다 다음 구조를 이해해야 합니다.
프로젝트 실행 구조:
```text
JobRegistry
    |
    | submit()
    v
ThreadJobExecutor
    |
    | threading.Thread()
    v
Worker Thread
    |
    | execute(request)
    v
run_job()
```

### 3.4 Python 비동기 프로그래밍(asyncio)

이 프로젝트에서 가장 헷갈릴 수 있는 부분입니다.
FastAPI는 비동기 처리를 지원하지만, 실제 작업은 별도의 쓰레드에서 실행됩니다.
따라서 다음 개념을 구분해야 합니다.

| 개념                       | 역할                 |
| ------------------------ | ------------------ |
| Thread                   | 별도 실행 흐름           |
| Coroutine                | 비동기 실행 단위          |
| async                    | 비동기 함수 선언          |
| await                    | 비동기 작업 대기          |
| Event Loop               | 비동기 작업 스케줄링        |
| asyncio.Queue            | 비동기 작업 간 데이터 전달    |
| asyncio.Event            | 비동기 이벤트 동기화        |
| asyncio.Future           | 비동기 결과 표현          |
| run_coroutine_threadsafe | 다른 쓰레드에서 코루틴 실행 예약 |
|                          |                    |

프로젝트 실행 흐름:

```text
FastAPI 이벤트 루프
    |
    v
작업 쓰레드
    |
    v
LangGraph 그래프 쓰레드
```

각 실행 흐름은 서로 다른 역할을 담당한다.
특히 이번 구조에서는 다음과 같은 차이가 중요합니다.
- FastAPI 이벤트 루프: HTTP 요청과 SSE 연결 관리
- 작업 쓰레드: 실제 파이프라인 작업 수행
- 그래프 쓰레드: LangGraph 실행
이 세 가지는 서로 다른 실행 흐름입니다.
### 3.5 FastAPI 아키텍처

```python
@router.post("/projects/{pid}/steps/{step}/run")
async def run_step(pid: str, step: str):
    ...
```

| 주제                | 설명                 |
| ----------------- | ------------------ |
| APIRouter         | API 라우터 분리         |
| Path Parameter    | URL 경로 매개변수        |
| Request Body      | JSON 요청 데이터        |
| Pydantic          | 요청 및 응답 데이터 검증     |
| Depends           | 의존성 주입             |
| Middleware        | HTTP 요청 공통 처리      |
| Exception Handler | 예외 처리 및 HTTP 응답 변환 |
| app.state         | 애플리케이션 상태 관리       |
| Lifespan          | 앱 시작 및 종료 시 리소스 관리 |
| BackgroundTasks   | FastAPI 백그라운드 작업   |

```python
app.state.job_registry = JobRegistry(
    executor=ThreadJobExecutor(execute)
)
```
이것은 앱이 실행되는 동안 공유할 객체를 애플리케이션 상태에 등록하는 구조입니다.
또한 FastAPI의 `BackgroundTasks`와 직접 구현한 `ThreadJobExecutor`의 차이도 알아두면 좋습니다.

### 3.6 작업 관리 시스템(Job Management)

이번 프로젝트의 핵심적인 설계 영역입니다.
JobRegistry는 단순히 쓰레드를 실행하는 클래스가 아닙니다.
작업의 생성, 상태 관리, 중복 실행 방지, 이벤트 보관, 취소 등의 책임을 갖는 작업 관리자입니다.

| 주제 | 설명 |
|---|---|
| Job | 하나의 작업 단위 |
| Job ID | 작업 식별자 |
| JobRequest | 작업 요청 데이터 |
| Job State | 작업 상태 관리 |
| Job Executor | 실제 작업 실행 담당 |
| Job Registry | 작업 등록 및 관리 |
| Cancellation Token | 작업 취소 신호 |
| Timeout | 작업 제한 시간 |
| Retry | 실패 작업 재시도 |
| Idempotency | 중복 요청 방지 |

Job 상태 전이:
```text
PENDING(작업 생성 및 대기)
   |
   v
RUNNING(작업 실행 중)
   |
   +----> SUCCEEDED(성공)
   |
   +----> FAILED(실패)
   |
   +----> CANCELED(취소)
```

여기서 중요한 것은 작업 상태와 작업 실행 자체를 분리하는 것입니다.

주요 책임 분리:
- JobRegistry: 작업 상태와 생명주기 관리
- ThreadJobExecutor: 실제 쓰레드 실행
- run_job(): 작업 실행 환경 준비
- run_step(): 단계별 실행 제어

이러한 책임 분리가 대규모 백엔드 시스템에서 매우 중요합니다.
### 3.7 Queue 및 이벤트 기반 프로그래밍

제시한 코드에서는 LangGraph가 실행되는 쓰레드와 작업을 중계하는 쓰레드가 분리되어 있습니다.
이때 Queue가 중요한 역할을 합니다.
```
Graph Thread
     |
     | 이벤트 생산
     v
    Queue
     |
     | 이벤트 소비
     v
Worker Thread
     |
     | emit()
     v
JobRegistry
     |
     v
SSE Client
```

| 주제               | 설명            |
| ---------------- | ------------- |
| Producer         | 이벤트 생산자       |
| Consumer         | 이벤트 소비자       |
| Queue            | 이벤트 전달 통로     |
| Blocking Queue   | 데이터가 올 때까지 대기 |
| Pub/Sub          | 발행 및 구독 구조    |
| Event Dispatcher | 이벤트 전달 담당     |
| Event Buffer     | 이벤트 임시 보관     |
| Event Ordering   | 이벤트 순서 보장     |

특히 다음 두 가지를 구분해야 합니다.
Queue 종류:
- `queue.Queue`: 일반 쓰레드 사이에서 사용하는 동기식 Queue
- `asyncio.Queue`: asyncio 코루틴 사이에서 사용하는 비동기 Queue

이 둘은 사용 목적과 실행 환경이 다르므로 구분해야 한다.

### 3.8 SSE(Server-Sent Events)

프론트엔드가 작업 실행 상태를 실시간으로 전달받는 기술입니다.
제시한 코드의 다음 API가 해당합니다.

```http
GET /jobs/{jobId}/events
```

| 주제                | 설명                   |
| ----------------- | -------------------- |
| HTTP Streaming    | HTTP 연결을 유지하며 데이터 전송 |
| SSE               | 서버에서 클라이언트로 이벤트 전송   |
| EventSource       | 브라우저 SSE 클라이언트       |
| StreamingResponse | FastAPI 스트리밍 응답      |
| Event ID          | 이벤트 식별자              |
| Heartbeat         | 연결 유지용 신호            |
| Reconnection      | 연결 끊김 후 재연결          |
| Event Buffer      | 이전 이벤트 보관            |

API 역할:
- `POST /projects/{pid}/steps/script/run`: 작업 생성 및 시작
- `GET /jobs/{jobId}/events`: 작업 진행 상황 실시간 전달

실제 동작 흐름은 다음과 같습니다.
```
Frontend
   |
   | POST /projects/{pid}/steps/script/run
   v
FastAPI
   |
   | 작업 시작
   v
JobRegistry
   |
   | jobId 반환
   v
Frontend
   |
   | GET /jobs/{jobId}/events
   v
SSE Connection
   |
   | started
   | plan
   | node_started
   | llm_token
   | node_finished
   | done
   v
Frontend UI 업데이트
```
여기서 중요한 개념은 POST와 SSE의 역할이 서로 다르다는 점입니다.
- POST: 작업을 생성하고 시작 요청
- SSE: 작업 진행 상황을 실시간 전달

### 3.9 소프트웨어 설계 패턴(Design Patterns)

제시한 코드에는 여러 설계 패턴이 활용되고 있습니다.
특히 `Registry`, `Executor`, `Runner` 구조를 이해하려면 다음 패턴을 공부해야 합니다.

| 패턴 | 설명 | 프로젝트 적용 |
|---|---|---|
| Registry | 객체 및 기능 등록 관리 | JobRegistry, RUNNERS |
| Strategy | 실행 알고리즘 교체 | StepRunner |
| Factory | 객체 생성 책임 분리 | 러너 생성 |
| Dependency Injection | 외부 객체 주입 | ThreadJobExecutor |
| Callback | 작업 결과 통지 | on_finish, emit |
| Adapter | 인터페이스 변환 | 이벤트 중계 |
| Observer | 이벤트 구독 및 통지 | SSE 이벤트 |
| Template Method | 공통 실행 흐름 정의 | 단계 실행 구조 |

Registry 패턴
실행할 객체들을 이름으로 등록하고 관리합니다.
```python
RUNNERS = {
    "research": research.RUNNER,
    "script": script.RUNNER,
    "render": render.RUNNER,
}
```

Strategy 패턴
실제 실행 알고리즘을 객체로 분리합니다.
```python
class StepRunner:
    def __init__(self, run):
        self.run = run

    def execute(self, ctx):
        return self.run(ctx)
```

두 패턴의 결합
```python
runner = RUNNERS.get(step)

if runner is None:
    raise ValueError("Unknown step")

result = runner.run(ctx)
```

Registry가 실행할 Strategy를 선택하고, 선택된 Strategy가 실제 작업을 수행한다.
이것이 질문에서 제시한 `run_step()`의 핵심 설계입니다.

### 3.10 LangGraph 및 AI 에이전트
마지막으로 대본 생성 그래프 자체를 이해하기 위한 영역입니다.

| 주제 | 설명 |
|---|---|
| StateGraph | 그래프 구성 |
| State | 노드 간 공유 데이터 |
| Node | 개별 실행 함수 |
| Edge | 노드 간 연결 |
| Conditional Edge | 조건에 따른 분기 |
| START / END | 그래프 시작 및 종료 |
| Compile | 그래프 실행 준비 |
| Invoke | 그래프 일괄 실행 |
| Stream | 그래프 실행 이벤트 수신 |
| Checkpoint | 그래프 상태 저장 및 복구 |

그래프 실행 예제:
```text
load_memory
     |
     v
write_script
     |
     v
guard_script
     |
     +---- 재작성 필요 ----> write_script
     |
     +---- 통과 ----------> finish
```

핵심 개념:
- Node: 실제 AI 작업을 수행하는 함수
- Edge: 다음 노드로 이동하는 실행 경로
- State: 노드들이 공유하는 작업 데이터

## 4. 실제 소스코드와 학습 영역 연결

| 프로젝트 코드 | 공부해야 할 기술 |
|---|---|
| `api/app.py` | 객체 생성, DI, 앱 생명주기 |
| `ThreadJobExecutor` | Thread, Callable, Callback |
| `JobRegistry` | Registry, 상태 관리, Lock |
| `JobRequest` | Dataclass, DTO |
| `run_job()` | 함수 호출, Context 관리, 예외 처리 |
| `run_step()` | Strategy, Registry, 상태 머신 |
| `load_runners()` | Registry, Factory |
| `stream_graph()` | Thread, Queue, Event |
| `_chunks()` | Producer-Consumer, 이벤트 중계 |
| `steps/script.py` | LangGraph, StateGraph |
| `GET /jobs/{jobId}/events` | SSE, HTTP Streaming |

## 5. 실습 프로젝트: Python Job Processing Server

FastAPI 기반 비동기 작업 처리 시스템을 직접 구현한다.

### 디렉터리 구조

```text
job_server/
├── main.py
├── core/
│   ├── job_registry.py
│   ├── job_executor.py
│   └── job_request.py
├── engine/
│   ├── runner.py
│   └── events.py
├── workers/
│   ├── script.py
│   └── research.py
└── api/
    ├── router.py
    └── schemas.py
```

### 구현할 기능

- POST /jobs: 작업 등록 및 실행
- JobRegistry: 작업 ID 및 상태 관리
- ThreadJobExecutor: 별도 쓰레드 실행
- Queue: 작업 이벤트 전달
- Callback: 작업 완료 통지
- GET /jobs/{id}: 작업 상태 조회
- GET /jobs/{id}/events: SSE 실시간 전송
- 작업 취소 및 예외 처리
- Registry 기반 Worker 동적 선택

## 6. 추천 학습 순서

| 순서 | 학습 영역 | 중요도 |
|---:|---|---|
| 1 | Python OOP 및 Dataclass | 필수 |
| 2 | 함수 전달, Callback, Callable | 필수 |
| 3 | Thread 및 동기화 | 필수 |
| 4 | Queue 및 Producer-Consumer | 필수 |
| 5 | asyncio 및 Event Loop | 필수 |
| 6 | FastAPI 아키텍처 | 필수 |
| 7 | Job 관리 및 상태 머신 | 필수 |
| 8 | Registry / Strategy 패턴 | 필수 |
| 9 | SSE 및 이벤트 스트리밍 | 중요 |
| 10 | LangGraph | 중요 |
| 11 | Factory / Observer 패턴 | 심화 |
| 12 | 예외 처리 및 취소 제어 | 심화 |
이 실습을 완성하면 제시한 프로젝트의 JobRegistry부터 ThreadJobExecutor, run_job, run_step, SSE까지 상당 부분을 직접 이해하고 구현할 수 있게 됩니다.

## 7. 최종 핵심 학습 영역 5가지

### 1. Python Thread + Queue
실제 작업이 어떻게 실행되고 쓰레드 간 이벤트가 어떻게 전달되는가?

### 2. asyncio + Event Loop
FastAPI의 비동기 요청 처리와 일반 쓰레드는 어떻게 연동되는가?

### 3. JobRegistry + Executor
작업의 생명주기를 어떻게 관리하고 실행 책임을 분리하는가?

### 4. Registry + Strategy 패턴
`step`이라는 문자열로 실행할 러너를 어떻게 동적으로 선택하는가?

### 5. SSE + LangGraph Streaming
AI 그래프의 실행 과정을 어떻게 프론트엔드에 실시간 전달하는가?

## 8. 결론

Python 문법 자체를 더 깊게 공부하기보다는 Thread, Queue, asyncio, Job 관리, 설계 패턴의 동작 원리를 이해하는 데 학습 시간을 집중하는 것이 효율적이다.

이 다섯 가지를 이해하면 제시한 프로젝트의 JobRegistry부터 ThreadJobExecutor, run_job, run_step, SSE까지 전체 실행 구조를 추적하고 직접 구현할 수 있는 기반을 갖추게 된다.
