
두 파일을 초보자용으로 설명하고, 실제로 돌아가는 예제를 만들어 실행까지 확인했습니다.

---

# 1. 한 줄 요약

| 파일                                                                                          | 비유              | 하는 일                                                           |
| ------------------------------------------------------------------------------------------- | --------------- | -------------------------------------------------------------- |
| [thread_executor.py](src/shorts_maker_server/modules/job/infrastructure/thread_executor.py) | **주방 요리사**      | 받은 주문(작업) 하나를 별도 스레드에서 실제로 실행한다                                |
| [registry.py](src/shorts_maker_server/modules/job/application/registry.py)                  | **홀 매니저 + 주문판** | 주문을 받고, 한 번에 하나만 돌게 막고, 진행 상황을 기록하고, 손님(구독자)에게 알려 주고, 취소를 처리한다 |

둘 사이의 약속(인터페이스)은 [executor.py](src/shorts_maker_server/modules/job/domain/executor.py)의 `JobExecutor`입니다. 그래서 나중에 요리사를 "다른 서버의 작업자"로 바꿔도 매니저(Registry)의 규칙은 그대로 둘 수 있습니다.

---

# 2. 왜 이렇게 나눴나: 스레드 두 종류

FastAPI 서버는 **이벤트 루프 스레드 하나**에서 HTTP 요청을 처리합니다. 영상 생성처럼 몇 분 걸리는 일을 여기서 돌리면 서버 전체가 멈춥니다. 그래서 이렇게 나눕니다.

```
[이벤트 루프 스레드]  ── HTTP 요청 처리, JobRegistry의 모든 메서드, Job 상태 변경
        ▲
        │  loop.call_soon_threadsafe(...)  ← 유일한 "다리"
        │
[작업 스레드]         ── ThreadJobExecutor가 띄움, 무거운 단계(run_job) 실행
```

**핵심 규칙:** 작업 스레드는 `Job` 객체를 직접 건드리지 않습니다. 이벤트나 종료 소식을 `call_soon_threadsafe`로 이벤트 루프에 **부탁**만 합니다(registry.py의 `post` 함수, [registry.py:172-178](src/shorts_maker_server/modules/job/application/registry.py#L172-L178)). 이렇게 하면 두 스레드가 같은 데이터를 동시에 고치는 문제(경쟁 상태)가 생기지 않습니다.

---

# 3. ThreadJobExecutor (짧아서 먼저 설명)

```python
def submit(self, request, token, on_finish):
    def work():                              # ← 새 스레드에서 돈다
        exc = None
        try:
            with cancel_scope(token):        # 이 스레드에 "취소 토큰"을 걸어 둔다
                self.execute(request)        # 진짜 일 (app.py에서 run_job을 넣어 줌)
        except BaseException as e:
            exc = e                          # 예외를 기억해 둔다
        finally:
            on_finish(exc)                   # 성공이든 실패든 딱 한 번 "끝났어요" 알림
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread                            # 바로 돌아온다 (기다리지 않음)
```

알아 둘 점:
- **`daemon=True`**: 서버가 꺼질 때 이 스레드가 남아 있어도 프로세스 종료를 막지 않습니다.
- **`cancel_scope(token)`**: 파이썬 스레드는 밖에서 강제로 멈출 수 없습니다. 그래서 작업 코드가 중간중간 `check_cancel()`을 부르고, 토큰이 취소 상태면 스스로 `Cancelled` 예외를 던져 멈춥니다([shared/cancel.py](src/shorts_maker_server/shared/cancel.py)).
- **`finally: on_finish(exc)`**: 어떻게 끝나든 반드시 한 번 호출됩니다. Registry는 이 신호를 받아야 "busy"를 풉니다.
- 예상한 예외(`RequestError`, `LockBusy`, `Cancelled`)는 로그를 남기지 않고, 그 밖의 예외만 traceback을 로그로 남깁니다.

---

# 4. JobRegistry

## 4-1. 작업 하나 = `Job` 객체

| 필드                            | 의미                                                |
| ----------------------------- | ------------------------------------------------- |
| `events`                      | 지금까지 나온 이벤트 버퍼(`seq` 번호 순). 재연결한 손님에게 다시 보낼 때 씁니다 |
| `listeners`                   | 지금 구독 중인 콜백들(SSE 연결)                              |
| `token`                       | 취소 토큰                                             |
| `started` / `done` / `exited` | 시작 신호를 받았나 / `done` 이벤트가 나왔나 / 스레드가 실제로 끝났나       |
| `done_event`, `exit_event`    | 위 상태를 `await`로 기다리기 위한 신호                         |

`done`과 `exited`를 따로 두는 이유는, `done` 이벤트가 나온 뒤에도 스레드가 정리 작업을 하느라 조금 더 살아 있을 수 있기 때문입니다. **새 작업은 `exited`가 될 때까지 막습니다.**

## 4-2. 메서드별 흐름

### `start()`: 작업 시작
1. 끝나지 않은(`exited`가 아닌) 작업이 있으면 **409 busy**를 던집니다. 한 번에 하나만 실행합니다.
2. `Job`을 만들고 `executor.submit(...)`으로 스레드를 띄웁니다.
3. 작업이 `{"type": "started"}`를 보낼 때까지 **최대 20초** 기다립니다.
   - started가 오면 `jobId`를 돌려줍니다.
   - 시작 전에 예외로 끝나면 `pre_start_error`가 예외를 HTTP 오류로 바꿔서 던집니다(400/409/500).
   - 20초가 지나면 취소하고 500을 던집니다.

started를 기다렸다 응답하는 이유는 주석에 있습니다. 화면이 응답을 받자마자 프로젝트를 다시 읽기 때문에, 그 시점에는 "실행 중" 표시가 이미 기록돼 있어야 합니다.

### `_push()`: 이벤트 기록과 배달
이벤트에 `seq`(1, 2, 3, ...)와 `at`(시각)을 붙여 버퍼에 넣고, 모든 구독자에게 보냅니다. `done`이 나오면 구독자 목록을 비우고, 그 뒤에 오는 이벤트는 버립니다.

### `subscribe(job_id, after_seq, listener)`: 구독
- 버퍼에서 `seq > after_seq`인 이벤트를 먼저 보내고, 이후 새 이벤트를 이어서 보냅니다.
- 이것이 SSE의 **`Last-Event-ID` 재연결**을 지원하는 방법입니다. 브라우저가 "5번까지 받았어"라고 하면 6번부터 보냅니다.
- 끝난 작업은 **10분 동안** 남겨 두므로(`KEEP_FINISHED_S`), 그 사이에는 나중에 붙어도 결과를 볼 수 있습니다.

### `on_finish`: 스레드가 끝났을 때 (start 안의 내부 함수)
스레드가 `done` 이벤트 없이 끝나면 Registry가 대신 `done`을 만들어 줍니다.
- 취소 중이었으면 `done canceled`
- 그 밖에는 `done failed` + 오류 메시지

덕분에 구독자는 **어떤 경우든 반드시 `done` 하나를 받습니다.**

### `cancel()`
토큰을 취소한 뒤, `done` 이벤트나 스레드 종료 중 먼저 오는 쪽을 `cancel_wait_s`초까지 기다립니다. 시간 안에 끝나지 않으면 로그만 남깁니다. 스레드는 강제로 죽일 수 없으므로, 스레드가 끝날 때까지 새 실행은 계속 409입니다.

### `shutdown()` / `leftover_threads()`
서버가 꺼질 때 모든 작업을 취소하고 스레드가 끝나기를 잠깐 기다립니다. `leftover_threads()`는 그래도 남은 스레드 목록이고, 종료 처리 코드가 이것을 보고 기다리지 않고 바로 끝낼지 판단합니다.

## 4-3. 전체 그림 (HTTP 경로와 연결)

```
POST /projects/{pid}/steps/{step}/run ─► registry.start() ─► executor.submit() ─► [작업 스레드] run_job
                                              ▲                                          │ emit(started/progress/done)
                                              └──── call_soon_threadsafe ◄───────────────┘
GET  /jobs/{id}/events (SSE)  ─► registry.subscribe()  ◄── _push()가 이벤트를 나눠 줌
POST /jobs/{id}/cancel        ─► registry.cancel() ─► token.cancel() ─► 작업이 check_cancel()에서 멈춤
```
(라우터: [router.py](src/shorts_maker_server/modules/job/presentation/router.py), 조립: [app.py:50](src/shorts_maker_server/api/app.py#L50))

---

# 5. 실행해 볼 수 있는 예제

진짜 `run_job` 대신 0.3초씩 5번 진행하는 가짜 작업을 넣은 예제입니다. 프로젝트의 실제 클래스를 그대로 씁니다.

파일: `C:\Users\hujii\AppData\Local\Temp\claude\s\374224605189\scratchpad\job_example.py`

```python
def fake_execute(r: JobRequest) -> None:       # 작업 스레드에서 돈다
    if r.step == "bad":
        raise ValueError("입력이 이상합니다")   # started 전 실패
    r.emit({"type": "started"})                 # 이게 와야 start()가 돌아온다
    for i in range(1, 6):
        time.sleep(0.3)
        check_cancel()                          # 취소됐으면 여기서 멈춤
        r.emit({"type": "progress", "message": f"{i}/5 처리 중"})
    r.emit({"type": "done", "status": "succeeded"})

registry = JobRegistry(ThreadJobExecutor(fake_execute), cancel_wait_s=5.0)
job_id = await registry.start("proj1", "script", None)
registry.subscribe(job_id, 0, print_listener)
...
```

`shorts_maker_server` 폴더에서 `uv run python <위 경로>`로 실행했고, 실제 출력은 다음과 같습니다(요약).

```
① 정상 실행            jobId = job_93895e28-4a2
② 실행 중에 또 시작     ApiError: 다른 작업이 실행 중입니다...        ← busy 규칙
③ 늦게 붙은 구독자B     seq=2부터 받음 (after_seq=1)                  ← 재연결
   구독자A/B 모두       ... seq=6 done succeeded
④ 끝난 작업 구독        버퍼 seq 1~6을 한꺼번에 받음                   ← 10분 보관
⑤ 취소                 seq=1 progress → seq=2 done canceled          ← Registry가 done을 대신 만듦
⑥ 시작 전 실패          ApiError: ValueError: 입력이 이상합니다       ← pre_start_error
```

출력 맨 위에 traceback이 하나 찍히는데, 이는 ⑥에서 일부러 낸 `ValueError`를 `ThreadJobExecutor`가 로그로 남긴 것입니다. 예상한 예외(`RequestError` 등)가 아니라서 로그가 남는 것이고, 정상 동작입니다.

**직접 바꿔 보면 이해가 빨라지는 실험**
- `fake_execute`에서 마지막 `done` emit을 지워 보세요. `done failed "작업이 done 없이 끝났습니다."`가 자동으로 생깁니다.
- `r.emit({"type": "started"})`을 지우고 `START_TIMEOUT_S`를 2로 줄여 보세요. 시간 초과 오류가 납니다.
- `check_cancel()`을 지우면 취소해도 작업이 끝까지 돕니다. 파이썬 스레드는 밖에서 멈출 수 없다는 점을 직접 확인할 수 있습니다.