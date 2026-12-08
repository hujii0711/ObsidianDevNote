`POST /projects/{pid}/steps/script/run`은 `script` 대본 생성 그래프를 작업으로 시작합니다. 전체 흐름은 **FastAPI 요청 → 작업 스레드 → `run_job()` → 단계 러너 → LangGraph 그래프 스레드 → 결과 저장 및 SSE 이벤트** 순서입니다.

### 1. 앱 설정 시 작업 실행기를 준비
앱이 생성될 때 [api/app.py (line 34)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/api/app.py:34)는 저장소 묶음과 `execute()` 함수를 만들고, `JobRegistry(ThreadJobExecutor(execute), ...)`를 앱 상태에 등록합니다.

`execute()`는 전달받은 작업 정보를 `run_job()`에 넘깁니다. 요청이 올 때 CLI를 실행하는 것은 아닙니다.

### 2. 요청을 라우터로 전달
FastAPI 앱의 공통 의존성인 `require_token`이 `X-Shorts-Token`을 확인합니다. 그 뒤 [modules/job/presentation/router.py (line 23)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py:23)의 `run_step()`이 실행됩니다.

라우터는 다음을 처리합니다.
- `require_step("script")`으로 단계 ID를 확인합니다.
- 요청 본문을 JSON으로 읽습니다. 본문은 선택 사항입니다.
- `JobRegistry.start(pid, "script", body)`를 호출합니다.

### 3. `JobRegistry`가 작업을 만들고 시작을 기다림
[JobRegistry.start() (line 122)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py:122)는 이미 끝나지 않은 작업이 있는지 확인합니다. 작업 중이면 `409 busy`를 반환합니다.
가능하면 `jobId`와 작업 상태를 만들고 실행기에 작업을 제출합니다. 이후 `started` 이벤트를 최대 20초 기다립니다. 시작 확인 전까지 POST 요청은 응답을 기다립니다.

### 4. 작업 스레드가 `run_job()`을 호출
[ThreadJobExecutor.submit() (line 22)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/infrastructure/thread_executor.py:22)가 `shorts-{jobId}`라는 daemon 스레드를 띄웁니다. 이 스레드에서 `api/app.py`의 `execute()`가 `run_job()`을 호출합니다.

`run_job()`은 작업 ID와 입력 형식을 확인하고 프로젝트를 불러옵니다. 이어 실행 잠금 `run.lock`과 선호 설정 세션을 열고, `run_step()`에 실행을 넘깁니다. 프로젝트가 없거나 잠금을 얻지 못하는 등 시작 전에 문제가 생기면 예외가 HTTP 오류로 변환됩니다.

### 5. `run_step()`이 프로젝트 상태를 `running`으로 바꾸고 이벤트 전송
[engine/runner.py (line 117)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py:117)의 `run_step()`은 등록된 `script` 러너와 선행 단계 조건을 확인합니다. 통과하면 프로젝트 파일에 `script` 상태를 `running`으로 기록합니다.

그 다음 `started`와 `plan` 이벤트를 보냅니다. `JobRegistry`가 `started`를 받으면 대기 중인 POST 요청을 풀어 `{"jobId":"…"}`를 응답합니다. 이때 대본 생성은 계속 진행 중입니다.

### 6. `script` 러너가 대본 그래프를 구성하고 입력 자료를 준비
`load_runners()`가 `script.RUNNER`를 등록합니다. 러너의 실제 함수는 [`steps/script.py`의 `run()` (line 63)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/steps/script.py:63)입니다.

여기서 선택된 기사와 출처 자료를 읽고 그래프 입력 상태를 만듭니다. 요청에 수정 코멘트가 있고 이전 대본이 있으면 해당 내용도 상태에 포함합니다. 이어 `build_script_graph()`가 LangGraph를 구성하고, `stream_graph()`를 호출해 실행합니다.

```
load_memory → write_script → guard_script
                            ├─ 재작성 조건 충족 → write_script 반복
                            └─ 그 외 → finish → 종료
```

### 7. 그래프 전용 스레드에서 노드를 실행
[`engine/events.py`의 `_chunks()` (line 156)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/events.py:156)가 `stream_graph`라는 daemon 스레드를 띄웁니다. LangGraph 그래프는 이 스레드에서 실행되고, `stream_graph()`를 호출한 작업 스레드는 큐에서 그래프 이벤트를 꺼냅니다.

- `load_memory`: 선호 데이터를 그래프 상태에 불러옵니다.
- `write_script`: LLM에 대본을 요청하고 `script.txt`로 저장합니다.
- `guard_script`: 대본의 길이·금지어·출처 관련 조건을 검사합니다. 다시 쓰기 조건에 해당하고 횟수가 남아 있으면 `write_script`로 돌아갑니다.

작업 스레드는 큐에서 받은 노드·로그·LLM 스트리밍 이벤트를 `emit()`으로 전달합니다. `JobRegistry`가 이를 작업 이벤트로 보관하고, SSE 구독자에게 전달합니다. 각 스레드의 역할은 다음과 같습니다.

```
FastAPI 이벤트 루프: 요청과 job/SSE 상태 관리
  └─ 작업 스레드: run_job(), run_step(), stream_graph()의 이벤트 중계
       └─ 그래프 스레드: LangGraph 노드와 LLM 호출
```

### 8. 결과를 저장하고 `done` 전송
그래프가 끝나면 `steps/script.py`가 대본을 hook/body/CTA로 정리하고 추가 가드 검사를 한 뒤 결과를 반환합니다. `run_step()`은 결과를 프로젝트 상태에 저장하고 `script`를 `succeeded`로 표시한 다음 `done` 이벤트를 보냅니다. 실패나 취소 때도 상태를 정리하고 각각 `failed` 또는 `canceled`인 `done`을 보냅니다.

프론트는 POST 응답으로 받은 `jobId`를 사용해 `GET /jobs/{jobId}/events`를 요청합니다. 이벤트는 POST 처리 중에도 버퍼에 쌓일 수 있으며, 뒤늦게 SSE를 연결해도 버퍼의 이벤트부터 받을 수 있습니다.

주요 연결 지점은 [라우터 (line 23)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py:23), [작업 관리 (line 122)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py:122), [앱 조립 (line 36)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/api/app.py:36), [run_job() (line 31)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/run_job.py:31), [대본 그래프 (line 45)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/steps/script.py:45)입니다.


---

3번에서 4번으로 넘어가는 핵심은 `JobRegistry`가 만든 `JobRequest`를 실행기에 제출하는 것입니다.

1. `JobRegistry.start()`가 `jobId`, 프로젝트 ID, 단계명, 입력값, 이벤트 전달 함수를 담은 `JobRequest`를 만듭니다.
2. `self.executor.submit(request, job.token, on_finish)`를 호출합니다. 여기서 `self.executor`는 앱 조립 시 만들어진 `ThreadJobExecutor`입니다.
3. `ThreadJobExecutor.submit()`은 `work()` 함수를 만들고, 이를 실행할 `threading.Thread`를 시작합니다. 스레드 이름은 `shorts-{jobId}`이고 daemon으로 설정됩니다.
4. 새 스레드의 `work()`가 `cancel_scope(token)`을 설정한 뒤 `self.execute(request)`를 호출합니다. `self.execute`는 `api/app.py`에서 `JobRegistry`에 전달했던 `execute()` 함수입니다.
5. 그 `execute()`가 `run_job(...)`을 호출하면서 `JobRequest`의 프로젝트 ID, 단계명, job ID, 입력값, 이벤트 콜백을 전달합니다.

```
JobRegistry.start()
  → ThreadJobExecutor.submit(JobRequest, token, on_finish)
    → 새 shorts-{jobId} 스레드의 work()
      → execute(request)             # api/app.py에서 정의
        → run_job(..., step="script", ...)
```

이때 `submit()`은 새 스레드 핸들을 즉시 반환하므로 `JobRegistry.start()`는 스레드 종료까지 기다리지 않습니다. 대신 이벤트 루프에서 `started` 이벤트가 오기를 기다립니다. 그 이벤트는 다음 실행 단계에서 `run_job()`이 `run_step()`까지 호출한 뒤 발생합니다.

---

`run_step()`은 단계명을 함수 안에서 `if step == "script"`처럼 직접 분기하지 않습니다. 호출자가 넘긴 문자열 `step`을 **등록된 러너 사전에서 키로 조회**해 해당 단계의 `StepRunner`를 선택합니다.

```python
if step not in STEP_IDS:
    raise RequestError(...)             # 허용된 단계 ID인지 확인

runner = runners.get(step)               # 이름으로 러너 조회
if runner is None:
    raise RequestError(...)             # 등록되지 않았거나 아직 실행할 수 없는 단계
```

웹 요청 경로의 `{step}` 값인 `"script"`가 `run_step()`까지 전달되고, `runners`는 `run_job()`이 넘깁니다. 보통 `api/app.py`의 `settings.runners`가 지정되어 있으면 그것을 사용하고, 지정되지 않았으면 `load_runners()`가 단계별 `RUNNER` 객체를 모아 만든 사전을 사용합니다.

`load_runners()`는 예를 들어 다음처럼 단계 이름과 러너를 연결합니다.

modules/pipeline/application/steps/registry.py
```python
RUNNERS.update(
    research=research.RUNNER,
    script=script.RUNNER,
    scenes=scenes.RUNNER,
    images=images.RUNNER,
    render=render.RUNNER,
)
```

따라서 `step == "script"`면 `runners["script"]`, `"render"`면 `runners["render"]`를 선택합니다. 각 `StepRunner`에는 해당 단계의 실행 함수(`run`)와 화면에 표시할 노드 목록 등이 들어 있습니다. 이후 `run_step()`은 선택된 객체의 `runner.run(ctx)`를 호출합니다.

코드 위치는 [run_step() (line 135)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py:135)과 [load_runners() (line 31)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/steps/registry.py:31)입니다.

---

JobRegistry와 ThreadJobExecutor 처리에 관련된 코드를 역할별로 목록화했습니다. 링크는 모두 `shorts_maker_server/src/shorts_maker_server/` 아래 경로이고, 표의 "파일"에는 그 뒤 경로만 적었습니다.

## 0. 전체 흐름

```
[조립]   app.py: JobRegistry(ThreadJobExecutor(execute)) → app.state.jobs
[HTTP]   router.py ─► registry.start / subscribe / cancel
[관리]   registry.py (이벤트 루프 스레드)
            │ executor.submit(request, token, on_finish)
[실행]   thread_executor.py ─► 작업 스레드: with cancel_scope(token): execute(request)
            │
[단계]   app.py execute ─► run_job ─► run_step (started → ... → done emit)
            │                  └► 그래프 스레드(events.py _chunks) ─► 노드들
[취소]   shared/cancel.py: CancelToken / check_cancel (노드 곳곳에서 확인)
[종료]   lifespan → registry.shutdown → __main__.exit_if_threads_left
```

## 1. 핵심 모듈 (`modules/job/`)

### 1-1. 인터페이스: [domain/executor.py](shorts_maker_server/src/shorts_maker_server/modules/job/domain/executor.py)
| 대상 | 위치 | 역할 |
|---|---|---|
| `JobRequest` | [:15](shorts_maker_server/src/shorts_maker_server/modules/job/domain/executor.py#L15) | 실행기에 넘기는 작업 하나(job_id, project_id, step, input, **emit**) |
| `JobHandle` | [:25](shorts_maker_server/src/shorts_maker_server/modules/job/domain/executor.py#L25) | 시작한 작업의 핸들(`is_alive`, `join`). `threading.Thread`가 그대로 만족 |
| `JobExecutor.submit` | [:35](shorts_maker_server/src/shorts_maker_server/modules/job/domain/executor.py#L35) | 약속: 곧바로 돌아오고, `on_finish`를 **정확히 한 번** 부른다 |

### 1-2. 관리자: [application/registry.py](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py)
| 대상 | 위치 | 역할 |
|---|---|---|
| 상수 `START_TIMEOUT_S`, `KEEP_FINISHED_S` | [:27-29](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L27-L29) | started 대기 20초, 끝난 작업 보관 10분 |
| `pre_start_error` | [:48](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L48) | 시작 전 예외 → HTTP 오류(400/409/500) |
| `Job` | [:61](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L61) | 작업 상태(버퍼, 구독자, 토큰, started/done/exited) |
| `_push` | [:97](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L97) | seq·at을 붙여 버퍼에 넣고 구독자에게 배달 |
| `_schedule_cleanup` | [:115](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L115) | 10분 뒤 목록에서 삭제 예약 |
| `start` | [:122](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L122) | busy 검사 → submit → started 대기 |
| └ `on_event` / `on_finish` / `post` | [:141](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L141) / [:149](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L149) / [:172](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L172) | 작업 스레드 → 이벤트 루프 다리(`call_soon_threadsafe`), done 보정 |
| `subscribe` | [:205](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L205) | `after_seq` 이후 버퍼 재전송 + 실시간 구독 |
| `cancel` | [:221](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L221) | 토큰 취소 → done 또는 스레드 종료 대기 |
| `leftover_threads` | [:247](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L247) | 남은 작업 스레드와 그래프 스레드 목록 |
| `shutdown` | [:258](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L258) | 서버 종료 때 전부 취소하고 `join` |

### 1-3. 실행기: [infrastructure/thread_executor.py](shorts_maker_server/src/shorts_maker_server/modules/job/infrastructure/thread_executor.py)
| 대상 | 위치 | 역할 |
|---|---|---|
| `Execute` 타입 | [:15](shorts_maker_server/src/shorts_maker_server/modules/job/infrastructure/thread_executor.py#L15) | 실제 일 함수의 모양 `(JobRequest) -> None` |
| `ThreadJobExecutor.submit` | [:22](shorts_maker_server/src/shorts_maker_server/modules/job/infrastructure/thread_executor.py#L22) | daemon 스레드 `shorts-{job_id}` 생성 |
| └ `work` | [:28-40](shorts_maker_server/src/shorts_maker_server/modules/job/infrastructure/thread_executor.py#L28-L40) | `cancel_scope(token)` 안에서 실행, 예외 기록, `finally: on_finish(exc)` |

### 1-4. HTTP 계층: `presentation/`
| 대상 | 위치 | 역할 |
|---|---|---|
| `POST /projects/{pid}/steps/{step}/run` | [router.py:23](shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py#L23) | `registry.start` → `{"jobId": ...}` |
| `GET /jobs/{id}/events` | [router.py:31](shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py#L31) | `registry.subscribe(..., queue.put_nowait)` → SSE |
| `POST /jobs/{id}/cancel` | [router.py:44](shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py#L44) | `registry.cancel` → 204 |
| `last_seq` | [sse.py:19](shorts_maker_server/src/shorts_maker_server/modules/job/presentation/sse.py#L19) | `Last-Event-ID` 헤더 → `after_seq` |
| `frame` / `_stream` | [sse.py:26](shorts_maker_server/src/shorts_maker_server/modules/job/presentation/sse.py#L26) / [:31](shorts_maker_server/src/shorts_maker_server/modules/job/presentation/sse.py#L31) | SSE 형식 변환, 15초 ping, done 뒤 닫기, 끊기면 `unsubscribe` |

## 2. 조립과 서버 수명

| 대상 | 위치 | 역할 |
|---|---|---|
| `execute` (클로저) | [api/app.py:36](shorts_maker_server/src/shorts_maker_server/api/app.py#L36) | `JobRequest` → `run_job(...)` 연결. `abandon_after_s=cancel_wait_s` |
| 조립 | [api/app.py:50](shorts_maker_server/src/shorts_maker_server/api/app.py#L50) | `JobRegistry(ThreadJobExecutor(execute), settings.cancel_wait_s)` |
| lifespan 종료 | [api/app.py:58](shorts_maker_server/src/shorts_maker_server/api/app.py#L58) | `await registry.shutdown()` |
| `app.state.jobs` | [api/app.py:71](shorts_maker_server/src/shorts_maker_server/api/app.py#L71) | 라우터가 registry를 꺼내는 곳 |
| `Settings.cancel_wait_s` | [core/config.py](shorts_maker_server/src/shorts_maker_server/core/config.py) | 환경변수 `SHORTS_CANCEL_WAIT_MS`(ms → 초) |
| `exit_if_threads_left` | [\_\_main\_\_.py:22](shorts_maker_server/src/shorts_maker_server/__main__.py#L22) | uvicorn 종료 뒤 남은 스레드가 있으면 `os._exit(0)` |

## 3. 작업 스레드 안에서 실행되는 코드 (`execute`가 부르는 쪽)

| 대상 | 위치 | 역할 |
|---|---|---|
| `run_job` | [pipeline/application/run_job.py:31](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/run_job.py#L31) | 입력 검사, `run.lock` 잡기, `run_step` 호출. 시작 전 오류는 **예외**로 올림 |
| `_wait_graph_threads` | [run_job.py:86](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/run_job.py#L86) | 취소 뒤 그래프 스레드를 `abandon_after_s`까지 기다림 |
| `run_step` | [engine/runner.py:117](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py#L117) | `_run` 표시, 실행, 결과 저장 |
| └ `emit started` | [runner.py:265](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py#L265) | registry `start()`를 풀어 주는 신호 |
| └ `emit done` (canceled / failed / succeeded) | [:301](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py#L301) / [:319](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py#L319) / [:340](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py#L340) | 구독자에게 보내는 마지막 이벤트 |
| └ `undo_mark`, `save_partial` | [:180](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py#L180), [:190](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py#L190) | 취소 때 상태 되돌리기, 취소 뒤 부분 저장 막기 |
| `_chunks` (그래프 스레드) | [engine/events.py:155](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/events.py#L155) | 그래프를 `stream_graph` 스레드에서 돌리고 `token.threads`에 등록 |
| `live_graph_threads` | [events.py:136](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/events.py#L136) | 현재 토큰의 살아 있는 그래프 스레드 |
| `route_output` | [shared/output.py](shorts_maker_server/src/shorts_maker_server/shared/output.py) | 작업 중 `print` → `log` 이벤트 |

**스레드는 세 겹입니다:** 이벤트 루프 → 작업 스레드(`shorts-job_…`) → 그래프 스레드(`stream_graph`) → LangGraph 노드 스레드. 위쪽 두 개는 Registry의 `live`가, 아래쪽은 `CancelToken.threads`가 추적합니다.


## 4. 취소 메커니즘

| 대상 | 위치 | 역할 |
|---|---|---|
| `Cancelled(BaseException)` | [shared/cancel.py:21](shorts_maker_server/src/shorts_maker_server/shared/cancel.py#L21) | `except Exception`에 잡히지 않도록 BaseException을 상속 |
| `CancelToken` | [cancel.py:28](shorts_maker_server/src/shorts_maker_server/shared/cancel.py#L28) | 취소 표시(`threading.Event`) + 그래프 스레드 목록 |
| `cancel_scope` | [cancel.py:53](shorts_maker_server/src/shorts_maker_server/shared/cancel.py#L53) | ContextVar에 토큰을 설정. ThreadJobExecutor가 사용 |
| `check_cancel` / `cancel_requested` / `request_cancel` | [cancel.py:81](shorts_maker_server/src/shorts_maker_server/shared/cancel.py#L81) / [:77](shorts_maker_server/src/shorts_maker_server/shared/cancel.py#L77) / [:67](shorts_maker_server/src/shorts_maker_server/shared/cancel.py#L67) | 노드가 확인하는 함수 |

`check_cancel()`을 부르는 확인 지점(작업이 실제로 멈추는 곳):

| 위치 | 시점 |
|---|---|
| [engine/events.py:179](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/events.py#L179) | 그래프 조각을 기다리는 0.1초마다 |
| [engine/instrument.py:39, 73](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/instrument.py#L39) | 도구 호출 앞뒤 |
| [progress.py:21](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/progress.py#L21) | 진행 메시지를 낼 때 |
| [nodes/scenes.py:53](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/nodes/scenes.py#L53), [steps/scenes.py:175](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/steps/scenes.py#L175) | 장면마다 LLM 호출 전 |
| [nodes/media.py:86, 211](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/nodes/media.py#L86) | 장면마다 TTS 전 |
| [media/render.py:127, 161](shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/media/render.py#L127) | 렌더 중 |
| [infrastructure/visuals.py:82, 95](shorts_maker_server/src/shorts_maker_server/modules/pipeline/infrastructure/visuals.py#L82) | 이미지 생성 |

## 5. 오류와 잠금 (busy가 두 종류)

| 대상 | 위치 | 역할 |
|---|---|---|
| Registry busy | [registry.py:124](shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py#L124) | **이 서버 안에서** 실행 중인 작업이 있으면 409 |
| `LockBusy` | [project/domain/run.py:17](shorts_maker_server/src/shorts_maker_server/modules/project/domain/run.py#L17) | **다른 프로세스**(예: CLI)가 `run.lock`을 쥐고 있으면 409 |
| `run_lock` | [project/infrastructure/file_lock.py:77](shorts_maker_server/src/shorts_maker_server/modules/project/infrastructure/file_lock.py#L77) | 파일 잠금 구현 |
| `RequestError` | [shared/exceptions.py](shorts_maker_server/src/shorts_maker_server/shared/exceptions.py) | invalid / not_found 등. `pre_start_error`가 변환 |
| 고아 복구 | [project/application/runs.py](shorts_maker_server/src/shorts_maker_server/modules/project/application/runs.py) | 서버가 죽어 `_run` 표시만 남은 단계를 다음 조회 때 failed로 정리 |

## 6. 같은 실행 경로를 쓰는 CLI (비교용)

| 위치 | 내용 |
|---|---|
| [cli/main.py:193](shorts_maker_server/src/shorts_maker_server/cli/main.py#L193) | Registry 없이 `with cancel_scope(): run_job(...)`을 직접 호출 |
| [cli/main.py:157](shorts_maker_server/src/shorts_maker_server/cli/main.py#L157) | SIGTERM을 받으면 `request_cancel()` |

`run_job`은 서버와 CLI가 함께 씁니다. Registry/Executor는 이것을 **서버용으로 감싼 층**입니다.

## 7. 테스트 (동작 명세로 읽기 좋음)

| 파일 | 확인하는 내용 |
|---|---|
| [tests/modules/job/infrastructure/test_thread_executor.py](shorts_maker_server/tests/modules/job/infrastructure/test_thread_executor.py) | 스레드 이름과 토큰 문맥, `on_finish`가 예외를 받는지 |
| [tests/test_jobs.py](shorts_maker_server/tests/test_jobs.py) | HTTP 경로 전체: seq/at, started가 버퍼에 들어가지 않음, 시작 전 오류 매핑, busy, 재연결, done 보정, 시작 시간 초과, 취소, 404, 토큰 필요 (21개) |
| [tests/test_lifecycle.py](shorts_maker_server/tests/test_lifecycle.py) | shutdown 취소와 대기, 멈춘 작업에서도 종료, SSE 끊김 시 구독 해제, ping, 10분 정리, 다른 스레드 이벤트의 순서 |
| [tests/test_exit.py](shorts_maker_server/tests/test_exit.py) | 그래프 노드가 막혀 있어도 `exit_if_threads_left`로 즉시 종료 |
| [tests/modules/pipeline/application/test_run_job.py](shorts_maker_server/tests/modules/pipeline/application/test_run_job.py) | `LockBusy`, 취소 뒤 `abandon_after_s` 동작 |
| [tests/shared/test_cancel.py](shorts_maker_server/tests/shared/test_cancel.py) | 토큰 격리, 문맥 복사, `live_threads` |
| [tests/conftest.py](shorts_maker_server/tests/conftest.py) | 테스트용 `cancel_wait_s=0.5`, 가짜 러너 |

**읽는 순서 추천:** executor.py(약속) → thread_executor.py → registry.py → router.py와 sse.py → app.py → run_job.py → cancel.py → test_jobs.py(시나리오 확인)