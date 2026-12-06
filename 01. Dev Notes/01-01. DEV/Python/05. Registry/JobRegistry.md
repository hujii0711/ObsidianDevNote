
`POST /projects/{pid}/steps/script/run` 요청은 FastAPI에서 **백그라운드 작업을 시작**하고, 단계가 실제로 시작된 뒤 `jobId`를 반환합니다. 이후 진행 상황은 별도의 SSE 요청으로 받습니다.

### 요청 처리 순서

1. **공통 인증 확인**  
    FastAPI 앱 전체에 걸린 `require_token`이 `X-Shorts-Token`을 확인합니다. 경로는 라우터에서 `/projects/{pid}/steps/{step}/run`으로 등록되어 있고, `{step}`에 `script`가 들어옵니다.
    
2. **단계명과 요청 본문 확인**  
    라우터의 `require_step(step)`이 단계명이 허용된 값인지 검사합니다. 요청 본문은 선택 사항으로 JSON을 읽습니다. 잘못된 단계명이나 본문이면 작업을 시작하기 전에 오류 응답을 반환합니다.
    
3. **작업 등록 및 실행 스레드 시작**  
    `JobRegistry.start()`가 이미 끝나지 않은 작업이 있는지 확인하고, 새 `jobId`를 만든 뒤 작업을 등록합니다. 이미 다른 작업이 실행 중이면 `409 busy`가 반환됩니다. 통과하면 `ThreadJobExecutor`가 **FastAPI 프로세스 안에 daemon 스레드 하나**를 띄웁니다.
    
4. **공통 단계 실행 함수 호출**  
    작업 스레드에서 `api/app.py`의 `execute()`가 `run_job()`을 호출합니다. 이 함수는 job ID와 입력값을 검사하고 프로젝트를 불러온 뒤, `run.lock`을 잡고 선호 설정을 엽니다. 잠금을 얻지 못하거나 실행 전 검증에 실패하면 HTTP 오류로 변환됩니다.
    
5. **`script` 단계 실행**  
    `run_step()`이 해당 단계의 실행 가능 여부와 선행 단계 상태를 확인합니다. 문제없으면 프로젝트의 `script` 상태를 `running`으로 기록하고, `started`와 단계별 `plan` 이벤트를 보냅니다. 이어 등록된 `script` 러너가 실제 작업을 수행하고 결과를 프로젝트에 저장합니다. 성공·실패·취소 모두 작업 종료 시 `done` 이벤트를 보냅니다.
    
6. **시작 응답과 진행 이벤트 전달**  
    `JobRegistry.start()`는 `started` 이벤트를 확인한 다음 HTTP 응답 `{"jobId":"…"}`을 돌려줍니다. `started`가 20초 안에 오지 않으면 작업을 취소하고 오류를 반환합니다. 프론트는 이후 `GET /jobs/{jobId}/events`로 SSE를 구독해 `plan`, 진행 이벤트, `done` 등을 받습니다.
    

흐름을 간단히 그리면 다음과 같습니다.

```
POST /projects/{pid}/steps/script/run
  → 토큰·단계·본문 확인
  → JobRegistry가 작업 등록
  → 작업 스레드에서 run_job()
  → 잠금·프로젝트·단계 조건 확인
  → script 러너 실행 및 결과 저장
  → started를 확인한 뒤 POST 응답에 jobId 반환
  → GET /jobs/{jobId}/events에서 진행 이벤트 수신
```

이 요청은 별도 프로세스를 띄우지 않습니다. 단계 실행과 결과 저장은 FastAPI 서버 프로세스 안의 작업 스레드에서 이뤄집니다. 관련 구현은 [router.py (line 23)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/presentation/router.py:23), [registry.py (line 123)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/job/application/registry.py:123), [run_job.py (line 31)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/run_job.py:31), [runner.py (line 117)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py:117)에 있습니다.

---

`POST /projects/{pid}/steps/script/run` 요청에서는 **작업용 스레드 안에서 `run_job()`이 실행되고, 그 안에서 대본 LangGraph가 별도의 그래프 스레드로 실행**됩니다. 즉, 이 요청은 CLI를 띄우지 않고 서버 프로세스 안에서 스레드 두 단계로 처리합니다.

### 실행 흐름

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

코드 위치: [script.py (line 45)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/steps/script.py:45), [nodes/script.py (line 24)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/nodes/script.py:24), [events.py (line 140)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/events.py:140), [runner.py (line 257)](/Users/fujii0711/Study/Shorts_Maker/shorts_maker_server/src/shorts_maker_server/modules/pipeline/application/engine/runner.py:257).

---

웹에서 `/projects/{pid}/steps/script/run`을 요청할 때 CLI의 `main.py`를 실행하지 않습니다.

FastAPI 라우터가 `JobRegistry`를 통해 작업 스레드를 시작하고, 그 스레드에서 `api/app.py`의 `execute()`가 `run_job()`을 호출합니다. CLI도 같은 `run_job()`을 사용하지만, `cli/main.py`는 터미널에서 `uv run -m shorts_maker_server.cli ...`로 명령을 직접 실행할 때만 진입점으로 쓰입니다.

---
이 프로젝트에서 `JobRegistry`를 둔 이유는 **오래 걸리는 단계 실행과 HTTP 요청·SSE 연결을 분리해 관리하기 위해서**입니다.

단계 실행 요청은 실행이 끝날 때까지 HTTP 요청을 붙잡지 않고, `JobRegistry`가 작업을 등록한 뒤 `started` 이벤트가 오면 `jobId`를 반환합니다. 프론트는 그 ID로 별도 SSE 연결을 열어 진행 상황을 받고, 필요하면 취소도 요청할 수 있습니다.

특히 이 프로젝트에서는 `JobRegistry`가 작업의 다음 상태를 관리합니다.

- 작업 중복 실행을 막고, `jobId`별 상태를 유지합니다.
- 작업에서 나온 이벤트를 순서와 함께 버퍼링해 SSE 구독자에게 전달합니다. 재연결 시 `Last-Event-ID` 다음부터 이어서 받을 수 있습니다.
- 취소 요청을 작업의 취소 토큰에 연결하고, 작업 종료를 기다립니다.
- 시작 전에 발생한 오류와 실행 도중 발생한 오류를 구분해 HTTP 오류 또는 `done` 이벤트로 전달합니다.

따라서 `JobRegistry`는 단순히 스레드를 띄우는 기능보다 **작업 상태, 이벤트, 취소, 재연결을 한곳에서 조정하는 역할**이 큽니다. 실제 파이프라인은 `run_job()`이 실행하고, `JobRegistry`는 웹 요청이 그 실행을 추적하고 제어할 수 있게 연결합니다.

---

`JobRegistry`는 FastAPI 안에서 단계 실행 작업을 **등록하고 상태와 이벤트를 관리하는 조정자**입니다. 실제 파이프라인 로직을 직접 수행하지는 않습니다.

이 코드에서 `JobRegistry`는 다음 일을 합니다.

- 새 `jobId`를 만들고 작업을 등록합니다.
- `ThreadJobExecutor`에 작업 실행을 맡깁니다.
- 작업 스레드에서 오는 이벤트를 서버 이벤트 루프로 전달하고, 순서 번호와 시각을 붙여 보관합니다.
- `started` 이벤트가 오면 실행 요청에 `jobId`를 돌려줍니다.
- SSE 구독자에게 진행 이벤트를 보내고, 취소 요청을 처리합니다.
- 이미 실행 중인 작업이 있으면 새 작업을 막고, 종료된 작업은 재접속을 위해 일정 시간 보관합니다.

역할을 나누면 `JobRegistry`는 **작업 관리**, `ThreadJobExecutor`는 **스레드 시작**, `run_job()`은 **단계 실행**을 담당합니다.

### `subprocess`와의 차이

| -        | 현재 방식: 스레드          | `subprocess`                 |
| -------- | ------------------- | ---------------------------- |
| 실행 단위    | FastAPI 프로세스 안의 스레드 | 별도 자식 프로세스                   |
| 데이터 전달   | 함수 호출, 메모리의 이벤트 콜백  | stdin/stdout, 소켓 등 프로세스 간 통신 |
| 자원·장애 격리 | 서버와 메모리·프로세스를 공유    | 프로세스 메모리와 종료를 분리할 수 있음       |
| 종료 방식    | 취소 토큰과 협력적 중단에 의존   | 프로세스 신호나 종료 API로 중단 가능       |
| 비용·구현    | 가볍고 직접 연결하기 쉬움      | 프로세스 시작과 통신 규약 관리가 추가됨       |

현재 구현은 `JobRegistry`가 `ThreadJobExecutor`를 사용해 같은 서버 프로세스 안에서 작업 스레드를 시작합니다. `subprocess`를 쓰면 CLI 같은 별도 프로그램으로 작업을 실행할 수 있지만, 현재 요청 흐름은 그렇게 동작하지 않습니다.

---
현재 구조와 요구사항을 보면 `JobRegistry`는 적절한 선택입니다. 다만 **작업 하나만 실행하는 로컬 서버**라는 규모에 맞춘 간단한 작업 관리자라고 볼 수 있습니다.

프로젝트는 긴 단계 실행을 시작한 뒤 `jobId`를 반환하고, 별도 SSE 연결로 진행 상황을 전달합니다. 중간에 취소하거나 SSE를 재연결할 수도 있습니다. `JobRegistry`는 이 상태와 이벤트 버퍼를 관리하고, `ThreadJobExecutor`는 같은 FastAPI 프로세스에서 작업을 실행합니다. 별도 인프라 없이 이 기능들을 한곳에서 처리한다는 점이 현재 프로젝트에 잘 맞습니다.

대체 방법도 있습니다.

- **FastAPI `BackgroundTasks`**: 짧고 단순한 후처리에 적합합니다. 작업 상태, 중복 실행 제한, 취소, 재연결 가능한 이벤트 버퍼를 직접 추가해야 해서 이 프로젝트에서는 결국 비슷한 관리 코드가 필요합니다.
- **`asyncio` 태스크나 `ThreadPoolExecutor`**: 실행 단위를 제공하지만, `jobId` 관리·이벤트 저장·SSE·취소 정책은 별도로 구현해야 합니다. 현재의 `JobRegistry`와 `ThreadJobExecutor`를 다른 실행기로 바꾸는 선택지입니다.
- **`subprocess`**: 작업을 별도 프로세스로 격리하고 싶을 때 적합합니다. 프로세스 간 이벤트 전달, 종료·취소, 자식 프로세스 복구를 추가로 설계해야 합니다. 현재 CLI를 그대로 자식 프로세스로 실행하는 것도 가능하지만, 지금 코드는 그렇게 하지 않습니다.
- **작업 큐(예: Celery, RQ)**: 작업을 여러 워커나 서버로 분산하고 재시도·지속성을 확보할 때 유리합니다. 대신 큐 브로커와 배포·운영 구성이 추가됩니다.

따라서 현재 단계에서는 `JobRegistry`를 유지하는 편이 자연스럽습니다. 여러 서버 인스턴스에서 공유해야 하거나, 서버 재시작 뒤에도 작업 상태를 복구해야 하거나, 장시간 작업을 프로세스 단위로 격리해야 하는 요구가 생기면 Redis 기반 작업 큐나 별도 워커를 검토할 시점입니다.

---

동시접속자가 많아지는 시스템이라면, **FastAPI 서버 안의 `JobRegistry`와 스레드만으로 작업을 관리하는 구조는 한계가 있습니다.** `JobRegistry`의 상태와 이벤트가 서버 프로세스 메모리에 있기 때문에, 여러 서버 인스턴스가 요청을 나눠 받으면 서로 상태를 공유하지 못하고 재시작 시 작업 정보도 사라집니다.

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