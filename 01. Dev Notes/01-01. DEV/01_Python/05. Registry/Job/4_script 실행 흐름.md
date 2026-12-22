
### JobRegistry 역할

`POST /projects/{pid}/steps/script/run` 요청에서는 **FastAPI 라우터가 `JobRegistry`를 통해 작업 스레드를 시작하고, 그 스레드에서 `api/app.py`의 `execute()`가 `run_job()`을 실행하고, 그 안에서 대본 LangGraph가 별도의 그래프 스레드로 실행**됩니다. 즉, 이 요청은 CLI를 띄우지 않고 서버 프로세스 안에서 스레드 두 단계로 처리합니다.

이 프로젝트에서 `JobRegistry`를 둔 이유는 **오래 걸리는 단계 실행과 HTTP 요청·SSE 연결을 분리해 관리하기 위해서**입니다.

<mark style="background:#d4b106">단계 실행 요청은 실행이 끝날 때까지 HTTP 요청을 붙잡지 않고, `JobRegistry`가 작업을 등록한 뒤 `started` 이벤트가 오면 `jobId`를 반환합니다. 프론트는 그 ID로 별도 SSE 연결을 열어 진행 상황을 받고, 필요하면 취소도 요청할 수 있습니다.</mark>

특히 이 프로젝트에서는 `JobRegistry`가 작업의 다음 상태를 관리합니다.

- 작업 중복 실행을 막고, `jobId`별 상태를 유지합니다.
- <mark style="background:#d4b106">작업에서 나온 이벤트를 순서와 함께 버퍼링해 SSE 구독자에게 전달</mark>합니다. 재연결 시 `Last-Event-ID` 다음부터 이어서 받을 수 있습니다.
- 취소 요청을 작업의 취소 토큰에 연결하고, 작업 종료를 기다립니다.
- 시작 전에 발생한 오류와 실행 도중 발생한 오류를 구분해 HTTP 오류 또는 `done` 이벤트로 전달합니다.

따라서 <mark style="background:#d4b106">`JobRegistry`는 단순히 스레드를 띄우는 기능보다 작업 상태, 이벤트, 취소, 재연결을 한곳에서 조정하는 역할이 큽니다. 실제 파이프라인은 `run_job()`이 실행하고, `JobRegistry`는 웹 요청이 그 실행을 추적하고 제어할 수 있게 연결</mark>합니다.

<mark style="background:#ff4d4f">`JobRegistry`는 FastAPI 안에서 단계 실행 작업을 등록하고 상태와 이벤트를 관리하는 조정자</mark>입니다. 실제 파이프라인 로직을 직접 수행하지는 않습니다.

이 코드에서 `JobRegistry`는 다음 일을 합니다.
>- 새 `jobId`를 만들고 작업을 등록합니다.
>- `ThreadJobExecutor`에 작업 실행을 맡깁니다.
>- 작업 스레드에서 오는 이벤트를 서버 이벤트 루프로 전달하고, 순서 번호와 시각을 붙여 보관합니다.
>- `started` 이벤트가 오면 실행 요청에 `jobId`를 돌려줍니다.
>- SSE 구독자에게 진행 이벤트를 보내고, 취소 요청을 처리합니다.
>- 이미 실행 중인 작업이 있으면 새 작업을 막고, 종료된 작업은 재접속을 위해 일정 시간 보관합니다.

역할을 나누면 `JobRegistry`는 **작업 관리**, `ThreadJobExecutor`는 **스레드 시작**, `run_job()`은 **단계 실행**을 담당합니다.

---

### 동시접속자 많은 시스템에서

동시접속자가 많아지는 시스템이라면, **FastAPI 서버 안의 `JobRegistry`와 스레드만으로 작업을 관리하는 구조는 한계가 있습니다.** `JobRegistry`의 상태와 이벤트가 서버 프로세스 메모리에 있기 때문에, <mark style="background:#d4b106">여러 서버 인스턴스가 요청을 나눠 받으면 서로 상태를 공유하지 못하고</mark> 재시작 시 작업 정보도 사라집니다.

보통은 **웹 서버와 작업 워커를 분리**합니다.

```
브라우저 → FastAPI 여러 인스턴스 → 작업 큐 → 워커 여러 개
                                  ↕
                          Redis / DB (상태·이벤트)
```

- FastAPI는 요청을 검증하고 작업을 큐에 등록한 뒤 `jobId`를 반환합니다.
- 별도 워커가 큐에서 작업을 가져와 실행합니다. CPU·GPU 작업량에 맞춰 워커 수를 조절합니다.
- Redis나 DB에 작업 상태를 저장해 어느 FastAPI 인스턴스에서도 조회·취소·SSE 재연결이 가능하도록 합니다.
- 작업 결과와 산출물은 모든 서버에서 접근할 수 있는 객체 스토리지나 공유 스토리지에 저장합니다.
- 서버 앞에는 로드밸런서를 둬 웹 요청을 분산합니다.

즉, **웹 요청의 동시성**은 FastAPI 인스턴스 확장으로, **영상 생성 작업의 처리량**은 워커와 큐로 확장하는 식입니다. 이 프로젝트처럼 GPU를 많이 쓰는 파이프라인은 접속자 수만큼 워커를 늘리기보다, GPU 용량에 맞춰 실행 수를 제한하고 큐에서 대기시키는 편이 적절합니다.

Redis 기반 큐와 지속적인 작업 상태가 일반적인 출발점입니다. 다만 실제 선택은 작업 시간, 재시도·우선순위 필요성, GPU 수, 허용 대기 시간, 배포 규모에 따라 달라집니다.

---

`POST /projects/{pid}/steps/script/run`은 `script` 대본 생성 그래프를 작업으로 시작합니다. 전체 흐름은 **FastAPI 요청 → 작업 스레드 → `run_job()` → 단계 러너 → LangGraph 그래프 스레드 → 결과 저장 및 SSE 이벤트** 순서입니다.

##### 1. 앱 설정 시 작업 실행기를 준비
앱이 생성될 때 [api/app.py (line 34)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/api/app.py:34)는 저장소 묶음과 `execute()` 함수를 만들고, <mark style="background:#d4b106">`JobRegistry(ThreadJobExecutor(execute), ...)`를 앱 상태에 등록</mark>합니다.

`execute()`는 전달받은 작업 정보를 <mark style="background:#d4b106">`run_job()`</mark>에 넘깁니다. 요청이 올 때 CLI를 실행하는 것은 아닙니다.

##### 2. 요청을 라우터로 전달
FastAPI 앱의 공통 의존성인 `require_token`이 `X-Shorts-Token`을 확인합니다. 그 뒤 [modules/job/presentation/router.py (line 23)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py:23)의 `run_step()`이 실행됩니다.

라우터는 다음을 처리합니다.
- `require_step("script")`으로 단계 ID를 확인합니다.
- 요청 본문을 JSON으로 읽습니다. 본문은 선택 사항입니다.
- `JobRegistry.start(pid, "script", body)`를 호출합니다.

##### 3. `JobRegistry`가 작업을 만들고 시작을 기다림
[JobRegistry.start() (line 122)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py:122)는 이미 끝나지 않은 작업이 있는지 확인합니다. 작업 중이면 `409 busy`를 반환합니다.
가능하면 `jobId`와 작업 상태를 만들고 실행기에 작업을 제출합니다. 이후 `started` 이벤트를 최대 20초 기다립니다. 시작 확인 전까지 POST 요청은 응답을 기다립니다.

##### 4. 작업 스레드가 `run_job()`을 호출
[ThreadJobExecutor.submit() (line 22)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/infrastructure/thread_executor.py:22)가 `shorts-{jobId}`라는 daemon 스레드를 띄웁니다. 이 스레드에서 `api/app.py`의 `execute()`가 `run_job()`을 호출합니다.

<mark style="background:#d4b106">`run_job()`은 작업 ID와 입력 형식을 확인하고 프로젝트를 불러옵니다. 이어 실행 잠금 `run.lock`과 선호 설정 세션을 열고, `run_step()`에 실행을 넘깁니다.</mark> 프로젝트가 없거나 잠금을 얻지 못하는 등 시작 전에 문제가 생기면 예외가 HTTP 오류로 변환됩니다.

##### 5. `run_step()`이 프로젝트 상태를 `running`으로 바꾸고 이벤트 전송
[engine/runner.py (line 117)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py:117)의 <mark style="background:#d4b106">`run_step()`은 등록된 `script` 러너와 선행 단계 조건을 확인</mark>합니다. 통과하면 프로젝트 파일에 `script` 상태를 `running`으로 기록합니다.

그 다음 `started`와 `plan` 이벤트를 보냅니다. <mark style="background:#ff4d4f">`JobRegistry`가 `started`를 받으면 대기 중인 POST 요청을 풀어 `{"jobId":"…"}`를 응답</mark>합니다. 이때 대본 생성은 계속 진행 중입니다.

##### 6. `script` 러너가 대본 그래프를 구성하고 입력 자료를 준비
`load_runners()`가 `script.RUNNER`를 등록합니다. 러너의 실제 함수는 [`steps/script.py`의 `run()` (line 63)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/steps/script.py:63)입니다.

여기서 선택된 기사와 출처 자료를 읽고 그래프 입력 상태를 만듭니다. 요청에 수정 코멘트가 있고 이전 대본이 있으면 해당 내용도 상태에 포함합니다. 이어 `build_script_graph()`가 LangGraph를 구성하고, `stream_graph()`를 호출해 실행합니다.

```
load_memory → write_script → guard_script
                            ├─ 재작성 조건 충족 → write_script 반복
                            └─ 그 외 → finish → 종료
```

##### 7. 그래프 전용 스레드에서 노드를 실행
[`engine/events.py`의 `_chunks()` (line 156)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/events.py:156)가 <mark style="background:#d4b106">`stream_graph`라는 daemon 스레드를 띄웁니다. LangGraph 그래프는 이 스레드에서 실행되고, `stream_graph()`를 호출한 작업 스레드는 큐에서 그래프 이벤트를 꺼냅니다.</mark>

- `load_memory`: 선호 데이터를 그래프 상태에 불러옵니다.
- `write_script`: LLM에 대본을 요청하고 `script.txt`로 저장합니다.
- `guard_script`: 대본의 길이·금지어·출처 관련 조건을 검사합니다. 다시 쓰기 조건에 해당하고 횟수가 남아 있으면 `write_script`로 돌아갑니다.

작업 스레드는 큐에서 받은 노드·로그·LLM 스트리밍 이벤트를 `emit()`으로 전달합니다. `JobRegistry`가 이를 작업 이벤트로 보관하고, SSE 구독자에게 전달합니다. 각 스레드의 역할은 다음과 같습니다.

📌 중요
```
FastAPI 이벤트 루프: 요청과 job/SSE 상태 관리
  └─ 작업 스레드: run_job(), run_step(), stream_graph()의 이벤트 중계
       └─ 그래프 스레드: LangGraph 노드와 LLM 호출
```

##### 8. 결과를 저장하고 `done` 전송
그래프가 끝나면 `steps/script.py`가 대본을 hook/body/CTA로 정리하고 추가 가드 검사를 한 뒤 결과를 반환합니다. `run_step()`은 결과를 프로젝트 상태에 저장하고 `script`를 `succeeded`로 표시한 다음 `done` 이벤트를 보냅니다. 실패나 취소 때도 상태를 정리하고 각각 `failed` 또는 `canceled`인 `done`을 보냅니다.

프론트는 POST 응답으로 받은 `jobId`를 사용해 `GET /jobs/{jobId}/events`를 요청합니다. 이벤트는 POST 처리 중에도 버퍼에 쌓일 수 있으며, 뒤늦게 SSE를 연결해도 버퍼의 이벤트부터 받을 수 있습니다.

주요 연결 지점은 [라우터 (line 23)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py:23), [작업 관리 (line 122)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py:122), [앱 조립 (line 36)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/api/app.py:36), [run_job() (line 31)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/run_job.py:31), [대본 그래프 (line 45)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/steps/script.py:45)입니다.

---

###  📌 실행 흐름

1. `JobRegistry`가 `ThreadJobExecutor`를 통해 작업 스레드를 시작합니다.
2. 작업 스레드가 `run_job()`을 호출해 프로젝트와 입력을 확인하고 `run.lock`을 잡습니다.
3. `run_step()`이 `started`와 `plan` 이벤트를 보낸 뒤 `script` 러너를 실행합니다. 이 시점에 POST 요청이 `jobId`를 응답합니다.
4. `script` 러너가 선택한 기사와 출처 자료를 읽고 LangGraph를 만듭니다.
5. `stream_graph()`가 그래프 전용 스레드를 만들고, 실행 스레드는 큐에서 그래프 이벤트를 받아 서버 이벤트 루프로 전달합니다.
6. 그래프 노드가 순서대로 대본을 생성·검사합니다. 결과가 준비되면 러너가 가드 결과를 계산하고, `run_step()`이 결과를 프로젝트에 저장한 뒤 `done` 이벤트를 보냅니다.

그래프 자체는 다음 순서입니다.

```
load_memory → write_script → guard_script
                            ├─ blocking 위반 + 재작성 횟수 남음 → write_script로 반복
                            └─ 그 외 → finish → 종료
```

- `load_memory`: 사용자 선호를 그래프 상태에 불러옵니다.
- `write_script`: 기사 자료를 바탕으로 LLM에 대본을 요청하고 `script.txt`에 기록합니다.
- `guard_script`: 길이·금지어·출처 일치 등의 검사를 합니다. blocking 위반이 있고 재작성 횟수가 남아 있으면 피드백을 넣어 다시 작성합니다.
- 그래프 종료 후 러너가 hook/body/CTA를 나누고 추가 가드 검사를 한 다음 결과를 프로젝트 상태에 저장합니다.

진행 이벤트는 `stream_graph()`가 만든 큐를 거쳐 작업 스레드 → `JobRegistry` → SSE 구독자 순서로 전달됩니다. 그래서 POST 응답으로 `jobId`를 받은 뒤에도 그래프는 계속 실행되며, 프론트는 `GET /jobs/{jobId}/events`로 상태를 받습니다.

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