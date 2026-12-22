
`shorts_maker_server` 프로젝트의 작업 실행 구조(JobRegistry · ThreadJobExecutor · run_job · LangGraph · SSE)를 이해하기 위해 작성한 문서들을 한 장으로 정리한 요약본이다.

원본 문서
- [[1_JobRegistry 개념]]: Registry 패턴 일반론
- [[2_ThreadJobExecutor 개념]]: 스레드 실행기 일반론 (asyncio / APScheduler)
- [[JobRegistry]]: 프로젝트에서 JobRegistry의 역할, 대안, 확장 방향
- [[3_JobRegistry와 ThreadExecutor 실행 흐름]]: 두 클래스 코드 해설과 실행 예제
- [[4_script 실행 흐름]]: `script` 단계 요청이 끝날 때까지의 전체 흐름
- [[5_shorts_maker Job 수행 이해를 위한 학습]]: 필요한 배경 지식 학습 로드맵

---

## 1. 한눈에 보기

```
POST /projects/{pid}/steps/script/run
  → 토큰·단계·본문 확인 (router)
  → JobRegistry.start()         : 작업 등록, 중복 실행 차단
  → ThreadJobExecutor.submit()  : daemon 작업 스레드 시작
  → execute() → run_job()       : 프로젝트 로드, run.lock 획득
  → run_step()                  : 러너 선택, 상태 running, started/plan 이벤트
  → (started 수신 시) POST 응답 {"jobId": "..."}
  → script 러너 → stream_graph() : LangGraph를 그래프 스레드에서 실행
  → 결과 저장 → done 이벤트
GET /jobs/{jobId}/events (SSE)  : 진행 이벤트 수신
POST /jobs/{jobId}/cancel       : 취소 요청
```

| 구성 요소 | 비유 | 책임 |
|---|---|---|
| `JobRegistry` | 홀 매니저 + 주문판 | 작업 상태·이벤트·취소·재연결 관리 (실행 로직은 수행하지 않음) |
| `ThreadJobExecutor` | 주방 요리사 | 받은 작업 하나를 별도 스레드에서 실행 |
| `JobExecutor` | 둘 사이의 약속 | 실행기 인터페이스. 실행기를 다른 구현으로 바꿔도 Registry 규칙은 유지 |
| `run_job()` | – | 실행 환경 준비 (입력 검증, 프로젝트 로드, 잠금, 선호 설정) |
| `run_step()` | – | 단계 실행 제어 (러너 선택, 상태 기록, 이벤트 전송, 결과 저장) |

> 웹 요청은 CLI(`cli/main.py`)나 별도 프로세스를 띄우지 않는다. CLI도 같은 `run_job()`을 쓰지만, 웹에서는 FastAPI 프로세스 안의 스레드에서 실행된다.

---

## 2. 일반 개념

### 2.1 JobRegistry 패턴
- 작업을 **이름(또는 ID)으로 중앙 등록하고 조회·실행·관리**하는 패턴. Python 표준 클래스가 아니다.
- 가장 단순한 형태는 `dict`에 `name → 함수`를 저장하는 것이며, 데코레이터(`@JobRegistry.register("name")`)로 선언만으로 등록할 수도 있다.
- Registry 자체는 스케줄러나 비동기 실행 엔진이 아니다. 실행 시점은 APScheduler, 분산 실행은 Celery/RQ 같은 도구와 조합한다.

### 2.2 ThreadJobExecutor
- 동기(블로킹) 함수를 **별도 스레드에서 실행해 이벤트 루프가 막히지 않게** 하는 실행기.
- 구현 방법: `asyncio.to_thread()`, `anyio.to_thread.run_sync()` (APScheduler 4.x 확장 API에서 `JobExecutor.run_job()` 구현). `CapacityLimiter`로 동시 스레드 수를 제한할 수 있다.
- Thread와 Process 실행기 비교:

| 구분 | Thread | Process |
|---|---|---|
| 메모리 | 공유 | 분리 |
| 생성 비용 | 낮음 | 높음 |
| 장애 격리 | 제한적 | 우수 |
| CPU 병렬 | GIL 영향 | 멀티코어 활용 |
| 적합한 작업 | I/O 중심 (API·파일·DB·네트워크) | CPU 중심 (이미지·수치 연산) |

- 관계: **Registry는 "어떤 작업이 있는가"**, **Executor는 "작업을 어떻게 실행하는가"**를 담당한다.

---

## 3. 프로젝트의 스레드 구조

```
FastAPI 이벤트 루프 : HTTP 요청, JobRegistry의 모든 메서드, Job 상태 변경, SSE
  └─ 작업 스레드 (shorts-{jobId}) : run_job(), run_step(), 그래프 이벤트 중계
       └─ 그래프 스레드 (stream_graph) : LangGraph 노드와 LLM 호출
```

- **핵심 규칙**: 작업 스레드는 `Job` 객체를 직접 수정하지 않는다. 이벤트와 종료 소식은 `loop.call_soon_threadsafe(...)`로 이벤트 루프에 **부탁**만 한다. 이 "다리" 덕분에 경쟁 상태가 생기지 않는다.
- 그래프 스레드 → 작업 스레드는 **Queue(Producer-Consumer)**로 이벤트를 전달하고, 작업 스레드가 `emit()`으로 JobRegistry에 넘긴다.

---

## 4. ThreadJobExecutor (프로젝트 구현)

```python
def submit(self, request, token, on_finish):
    def work():
        exc = None
        try:
            with cancel_scope(token):     # 이 스레드에 취소 토큰 연결
                self.execute(request)     # app.py의 execute → run_job
        except BaseException as e:
            exc = e
        finally:
            on_finish(exc)                # 어떻게 끝나든 정확히 한 번 호출
    thread = threading.Thread(target=work, name=f"shorts-{job_id}", daemon=True)
    thread.start()
    return thread                         # 기다리지 않고 즉시 반환
```

- `daemon=True`: 서버 종료 시 프로세스 종료를 막지 않는다.
- **협력적 취소**: Python 스레드는 밖에서 강제로 멈출 수 없다. 작업 코드가 중간중간 `check_cancel()`을 호출하고, 토큰이 취소 상태면 스스로 `Cancelled`를 던진다.
- 예상된 예외(`RequestError`, `LockBusy`, `Cancelled`)는 로그 없이 처리하고, 그 외 예외만 traceback을 남긴다.
- `execute`는 함수 자체를 주입받는다 (일급 함수, 의존성 주입):
  `app.state.job_registry = JobRegistry(ThreadJobExecutor(execute), ...)`

---

## 5. JobRegistry (프로젝트 구현)

### 5.1 Job 객체

| 필드 | 의미 |
|---|---|
| `events` | `seq` 순서의 이벤트 버퍼 (재연결 시 재전송용) |
| `listeners` | 현재 구독 중인 SSE 콜백 |
| `token` | 취소 토큰 |
| `started` / `done` / `exited` | 시작 신호 수신 / `done` 이벤트 발생 / 스레드 실제 종료 |
| `done_event`, `exit_event` | 위 상태를 `await`로 기다리기 위한 신호 |

`done` 뒤에도 스레드가 정리 작업으로 더 살아 있을 수 있으므로, **새 작업은 `exited`가 될 때까지 막는다.**

### 5.2 메서드별 동작

| 메서드 | 동작 |
|---|---|
| `start()` | 끝나지 않은 작업이 있으면 **409 busy**. `JobRequest`(jobId, pid, step, 입력, emit 콜백)를 만들어 `executor.submit()` 후 `started`를 **최대 20초** 대기. 시작 전 예외는 `pre_start_error`가 HTTP 오류(400/409/500)로 변환, 시간 초과 시 취소 후 500 |
| `_push()` | 이벤트에 `seq`와 `at`(시각)을 붙여 버퍼에 저장하고 모든 구독자에게 전달. `done` 이후 이벤트는 버림 |
| `subscribe()` | `seq > after_seq`인 버퍼 이벤트부터 보내고 새 이벤트를 이어서 전달 → SSE **`Last-Event-ID` 재연결** 지원. 끝난 작업은 **10분 보관**(`KEEP_FINISHED_S`) |
| `on_finish` | 스레드가 `done` 없이 끝나면 Registry가 대신 `done canceled` 또는 `done failed`를 생성 → 구독자는 **항상 `done`을 하나 받는다** |
| `cancel()` | 토큰 취소 후 `done` 또는 스레드 종료를 `cancel_wait_s`까지 대기. 스레드는 강제 종료가 불가하므로 끝날 때까지 새 실행은 409 |
| `shutdown()` / `leftover_threads()` | 서버 종료 시 모든 작업 취소, 남은 스레드를 확인해 종료 처리 판단 |

**`started`를 기다렸다가 응답하는 이유**: 프론트가 응답을 받자마자 프로젝트를 다시 읽으므로, 그 시점에 이미 `running` 상태가 기록되어 있어야 한다.

---

## 6. `script` 단계 실행 흐름

1. **앱 조립**: `api/app.py`가 `JobRegistry(ThreadJobExecutor(execute))`를 `app.state`에 등록.
2. **라우터**: `require_token`이 `X-Shorts-Token` 확인 → `require_step("script")` → 본문(선택) JSON 읽기 → `JobRegistry.start(pid, "script", body)`.
3. **작업 등록**: busy 확인, `jobId` 생성, `JobRequest` 제출, `started` 대기.
4. **작업 스레드**: `work()` → `execute(request)` → `run_job()`이 job ID·입력 검증, 프로젝트 로드, `run.lock`·선호 설정 세션을 열고 `run_step()` 호출. 시작 전 실패는 HTTP 오류가 된다.
5. **`run_step()`**: 러너와 선행 단계 조건 확인 → `script` 상태를 `running`으로 기록 → `started`, `plan` 이벤트 전송 → **이 시점에 POST가 `jobId` 응답** (대본 생성은 계속 진행).
6. **script 러너** (`steps/script.py`의 `run()`): 선택한 기사·출처 자료(수정 코멘트와 이전 대본 포함)로 상태를 만들고 `build_script_graph()` → `stream_graph()`.
7. **그래프 스레드**에서 노드 실행:

```
load_memory → write_script → guard_script
                            ├─ blocking 위반 + 재작성 횟수 남음 → write_script 반복
                            └─ 그 외 → finish → 종료
```

   - `load_memory`: 사용자 선호를 그래프 상태에 로드
   - `write_script`: LLM으로 대본 생성 후 `script.txt`에 저장
   - `guard_script`: 길이·금지어·출처 일치 검사, 위반 시 피드백을 넣어 재작성
8. **마무리**: hook/body/CTA로 분리 후 추가 가드 검사 → `run_step()`이 결과 저장, `succeeded` 표시 → `done` 전송. 실패·취소도 각각 `failed`/`canceled`인 `done`을 보낸다.

### 단계 러너 선택 (Registry + Strategy)
`run_step()`은 `if step == "script"`처럼 분기하지 않고 **러너 사전에서 키로 조회**한다.

```python
if step not in STEP_IDS:
    raise RequestError(...)
runner = runners.get(step)        # load_runners()가 만든 사전
if runner is None:
    raise RequestError(...)
runner.run(ctx)
```

`load_runners()`는 `research`, `script`, `scenes`, `images`, `render`를 각 `RUNNER`와 연결한다 (`settings.runners`가 있으면 그것을 우선 사용).

---

## 7. 왜 JobRegistry인가 / 대안

**도입 이유**: 오래 걸리는 단계 실행과 HTTP 요청·SSE 연결을 분리하기 위해서. 작업 상태, 이벤트 버퍼, 취소, 재연결을 한곳에서 조정한다.

**현재 방식(스레드)과 subprocess 비교**

| 구분 | 스레드 (현재) | subprocess |
|---|---|---|
| 실행 단위 | FastAPI 프로세스 안의 스레드 | 별도 자식 프로세스 |
| 데이터 전달 | 함수 호출, 메모리 콜백 | stdin/stdout, 소켓 등 IPC |
| 격리 | 메모리·프로세스 공유 | 분리 가능 |
| 종료 | 취소 토큰 기반 협력적 중단 | 신호·종료 API로 강제 중단 가능 |
| 비용 | 가볍고 연결이 쉬움 | 프로세스 시작·통신 규약 관리 필요 |

**대안 검토**
- `BackgroundTasks`: 짧은 후처리용. 상태·중복 제한·취소·이벤트 버퍼를 결국 직접 구현해야 한다.
- `asyncio` 태스크 / `ThreadPoolExecutor`: 실행 단위만 제공. 실행기 교체 선택지 정도.
- `subprocess`: 프로세스 격리가 필요할 때. 이벤트 전달·종료·복구 설계가 추가된다.
- Celery/RQ 등 작업 큐: 분산·재시도·지속성에 유리하지만 브로커와 운영 부담이 추가된다.

**결론**: 작업 하나만 실행하는 로컬 서버 규모에는 현재 JobRegistry가 적합하다.

**확장이 필요해지는 시점**: 여러 서버 인스턴스에서 상태를 공유해야 하거나, 재시작 후 작업 복구가 필요하거나, 프로세스 단위 격리가 필요할 때.

```
브라우저 → FastAPI 여러 인스턴스 → 작업 큐 → 워커 여러 개
                                  ↕
                          Redis / DB (상태·이벤트)
```

- 웹 요청 동시성은 FastAPI 인스턴스 확장으로, 작업 처리량은 워커와 큐로 확장한다.
- GPU 중심 파이프라인은 접속자 수가 아니라 **GPU 용량에 맞춰 동시 실행 수를 제한**하고 큐에서 대기시킨다.
- 산출물은 객체 스토리지 같은 공유 저장소에 둔다.

---

## 8. 학습 로드맵 요약

| 순서 | 영역 | 프로젝트 연결 지점 |
|---:|---|---|
| 1 | OOP, Dataclass | `JobRequest`, 클래스 간 조합 |
| 2 | Callable, Callback, 일급 함수 | `ThreadJobExecutor(execute)`, `on_finish`, `emit` |
| 3 | Thread, Lock, Event | `ThreadJobExecutor`, `JobRegistry` |
| 4 | Queue, Producer-Consumer | `stream_graph()`, `_chunks()` |
| 5 | asyncio, Event Loop | `call_soon_threadsafe`, `started` 대기 |
| 6 | FastAPI (Router, DI, app.state, Lifespan) | `api/app.py`, `router.py` |
| 7 | Job 상태 관리 | PENDING → RUNNING → SUCCEEDED / FAILED / CANCELED |
| 8 | Registry / Strategy 패턴 | `RUNNERS`, `StepRunner`, `run_step()` |
| 9 | SSE | `GET /jobs/{jobId}/events`, `Last-Event-ID` |
| 10 | LangGraph | `StateGraph`, Node, Conditional Edge, Stream |

**핵심 5가지**: ① Thread + Queue ② asyncio + Event Loop ③ JobRegistry + Executor ④ Registry + Strategy ⑤ SSE + LangGraph Streaming

---

## 9. 주요 코드 위치

`shorts_maker_server/src/shorts_maker_server/` 기준

| 파일 | 내용 |
|---|---|
| `api/app.py` | `execute()` 정의, `JobRegistry` 조립 |
| `modules/job/presentation/router.py` | `/projects/{pid}/steps/{step}/run` 라우터 |
| `modules/job/application/registry.py` | `JobRegistry` (`start()`, `post`, `subscribe()` 등) |
| `modules/job/domain/executor.py` | `JobExecutor` 인터페이스 |
| `modules/job/infrastructure/thread_executor.py` | `ThreadJobExecutor.submit()` |
| `shared/cancel.py` | `cancel_scope`, `check_cancel`, `Cancelled` |
| `modules/pipeline/application/run_job.py` | `run_job()` |
| `modules/pipeline/application/engine/runner.py` | `run_step()` |
| `modules/pipeline/application/engine/events.py` | `stream_graph()`, `_chunks()` |
| `modules/pipeline/application/steps/registry.py` | `load_runners()` |
| `modules/pipeline/application/steps/script.py` | script 러너, 대본 그래프 |
| `modules/pipeline/application/nodes/script.py` | 대본 그래프 노드 |
