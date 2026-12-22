
# Python ThreadJobExecutor란?

`ThreadJobExecutor`는 Python에서 **작업(Job)을 별도의 스레드(Thread)에서 실행하도록 하는 실행기(Executor)**를 의미한다.

특히 Python의 비동기 프레임워크인 `asyncio`나 APScheduler에서 동기 함수(Synchronous Function)를 실행할 때 유용하다.

핵심 목적은 다음과 같다.
- 동기 작업을 별도의 스레드에서 실행
- 메인 이벤트 루프(Event Loop)의 블로킹 방지
- 여러 작업을 병렬적으로 처리
- 스레드 개수를 제한하여 시스템 자원 관리

참고로 `ThreadJobExecutor`라는 이름은 여러 프로젝트에서 사용된다. 여기서는 APScheduler의 확장 API를 중심으로 설명한다.

## 1. ThreadJobExecutor가 필요한 이유

먼저 Python의 비동기 실행 구조를 이해해야 한다.
Python에서 `asyncio`는 하나의 이벤트 루프를 중심으로 비동기 작업을 처리한다.
그런데 동기 함수가 실행 시간이 오래 걸리면 이벤트 루프가 블로킹될 수 있다.

### 1.1 일반적인 비동기 실행

```python
import asyncio

async def task_a():
    print("Task A 시작")
    await asyncio.sleep(3)
    print("Task A 종료")


async def task_b():
    print("Task B 시작")
    await asyncio.sleep(1)
    print("Task B 종료")


async def main():
    await asyncio.gather(
        task_a(),
        task_b()
    )


asyncio.run(main())
```

`asyncio.sleep()`은 실제로 스레드를 블로킹하지 않기 때문에 두 작업이 동시에 진행될 수 있다.

### 1.2 문제 상황: 동기 함수 실행

```python
import asyncio
import time

def blocking_job():
    print("작업 시작")

    time.sleep(5)

    print("작업 종료")


async def main():
    blocking_job()

    print("다른 비동기 작업 실행")


asyncio.run(main())
```

이 경우 `time.sleep(5)`가 이벤트 루프를 5초 동안 블로킹한다.

이벤트 루프가 블로킹되면 다른 비동기 작업도 실행되지 못한다.

## 2. ThreadJobExecutor의 동작 원리

ThreadJobExecutor는 동기 함수를 별도의 스레드에서 실행하고, 실행 결과를 비동기 방식으로 반환한다.

```
             Async Event Loop
                    |
             동기 작업 실행 요청
                    |
                    v
             ThreadJobExecutor
                    |
          ┌─────────┼─────────┐
          |         |         |
          v         v         v
       Thread 1  Thread 2  Thread 3
          |         |         |
        Job A     Job B     Job C
          |         |         |
          └─────────┼─────────┘
                    |
               작업 결과 반환
                    |
                    v
             Async Event Loop
```

중요한 점은 스레드에서 동기 작업을 실행하더라도 이벤트 루프는 계속 다른 비동기 작업을 처리할 수 있다는 것이다.

## 3. 간단한 ThreadJobExecutor 구현

Python의 `asyncio`와 `asyncio.to_thread()`를 사용하면 직접 구현할 수 있다.

```python
import asyncio
import time


class ThreadJobExecutor:

    async def execute(self, func, *args, **kwargs):
        return await asyncio.to_thread(
            func,
            *args,
            **kwargs
        )


# 동기 작업
def data_collection(name):
    print(f"{name} 작업 시작")

    time.sleep(3)

    print(f"{name} 작업 종료")

    return f"{name} 완료"


async def main():

    executor = ThreadJobExecutor()

    results = await asyncio.gather(
        executor.execute(data_collection, "Job A"),
        executor.execute(data_collection, "Job B"),
        executor.execute(data_collection, "Job C")
    )

    print(results)


asyncio.run(main())
```

**실행 결과 예시**

```
Job A 작업 시작
Job B 작업 시작
Job C 작업 시작

Job A 작업 종료
Job B 작업 종료
Job C 작업 종료

['Job A 완료', 'Job B 완료', 'Job C 완료']
```

각 작업은 별도 스레드에서 실행될 수 있으므로 세 작업이 순차적으로 실행되는 것을 방지할 수 있다.

`asyncio.to_thread()`는 Python 3.9부터 제공된다.

## 4. APScheduler에서 제공하는 ThreadJobExecutor

실제 프로젝트에서는 APScheduler의 확장 API를 통해 ThreadJobExecutor를 구현할 수 있다.

APScheduler는 Python의 대표적인 작업 스케줄링 라이브러리다.

여기서 중요한 차이가 있다.

- **APScheduler**: 작업을 언제 실행할지 결정
- **ThreadJobExecutor**: 작업을 어떤 실행 환경에서 처리할지 결정

공식 APScheduler 확장 API에서는 `JobExecutor`를 상속하여 `run_job()`을 구현하는 방식을 소개한다.

### 4.1 설치

```
pip install apscheduler anyio
```

### 4.2 ThreadJobExecutor 구현

```python
from functools import partial
from typing import Any, Callable

from anyio import to_thread

from apscheduler import Job
from apscheduler.abc import JobExecutor


class ThreadJobExecutor(JobExecutor):

    async def run_job(
        self,
        func: Callable[..., Any],
        job: Job
    ) -> Any:

        wrapped = partial(
            func,
            *job.args,
            **job.kwargs
        )

        return await to_thread.run_sync(wrapped)
```

여기서 핵심 코드를 살펴보자.

**① partial()**

```python
wrapped = partial(
    func,
    *job.args,
    **job.kwargs
)
```

실행할 함수와 인자를 하나의 호출 가능한 객체로 묶는다.

**② to_thread.run_sync()**

```python
return await to_thread.run_sync(wrapped)
```

동기 함수를 별도의 스레드에서 실행하고, 완료 결과를 비동기 방식으로 반환한다.

즉, APScheduler가 전달한 Job의 실행 함수를 스레드에서 처리하는 구조다.

### 4.3 스레드 개수 제한하기

실제 운영 환경에서는 동시에 실행할 스레드 개수를 제한하는 것이 좋다.

AnyIO의 `CapacityLimiter`를 활용할 수 있다.

```python
from contextlib import AsyncExitStack
from functools import partial
from typing import Any, Callable

from anyio import CapacityLimiter, to_thread

from apscheduler import Job
from apscheduler.abc import JobExecutor


class ThreadJobExecutor(JobExecutor):

    def __init__(self, max_threads: int = 5):
        self.max_threads = max_threads

    async def start(self, exit_stack: AsyncExitStack) -> None:
        self.limiter = CapacityLimiter(self.max_threads)

    async def run_job(
        self,
        func: Callable[..., Any],
        job: Job
    ) -> Any:

        wrapped = partial(
            func,
            *job.args,
            **job.kwargs
        )

        return await to_thread.run_sync(
            wrapped,
            limiter=self.limiter
        )
```

이제 최대 5개의 작업만 동시에 스레드에서 실행하도록 제한할 수 있다.

**참고:** APScheduler 4.x 계열의 확장 API를 기준으로 이해해야 한다. APScheduler 3.x와 4.x는 Executor API가 다르므로 버전을 확인해야 한다.

## 5. ThreadJobExecutor와 ProcessJobExecutor 비교

작업 실행기를 이해할 때 Thread와 Process의 차이를 아는 것이 중요하다.

| 구분        | ThreadJobExecutor | ProcessJobExecutor |
| --------- | ----------------- | ------------------ |
| 실행 단위     | 스레드               | 프로세스               |
| 메모리       | 프로세스 내 메모리 공유     | 별도 메모리 공간          |
| 생성 비용     | 상대적으로 낮음          | 상대적으로 높음           |
| 데이터 공유    | 비교적 쉬움            | IPC 등 필요           |
| 장애 격리     | 제한적               | 상대적으로 우수           |
| CPU 병렬 처리 | GIL 영향            | 멀티코어 활용 가능         |
| 적합한 작업    | I/O 중심 작업         | CPU 중심 작업          |

### 5.1 ThreadJobExecutor가 적합한 경우

- 외부 API 호출
- 파일 읽기 및 쓰기
- 데이터베이스 조회
- 네트워크 통신
- 블로킹 방식의 라이브러리 실행

### 5.2 ProcessJobExecutor가 적합한 경우

- 대규모 이미지 처리
- CPU 집약적인 데이터 분석
- 대규모 수치 연산
- 멀티코어를 활용한 병렬 계산

Python의 일반적인 GIL 환경에서는 스레드를 여러 개 사용하더라도 CPU 연산이 비례해서 빨라지지는 않는다.

## 6. JobRegistry와 ThreadJobExecutor의 관계

앞서 살펴본 JobRegistry와 ThreadJobExecutor는 역할이 서로 다르다.

|구분|JobRegistry|ThreadJobExecutor|
|---|---|---|
|핵심 역할|작업 등록 및 관리|작업 실행|
|주요 기능|등록, 조회, 검색|스레드 기반 실행|
|관심사|어떤 작업이 있는가?|작업을 어떻게 실행할 것인가?|
|주요 기술|Dictionary, Map|Thread, asyncio, AnyIO|

두 개념을 함께 사용한다면 다음과 같은 구조를 만들 수 있다.

```
               JobRegistry
                    |
              작업 등록 및 조회
                    |
                    v
               JobExecutor
                    |
          ┌─────────┴─────────┐
          |                   |
    ThreadExecutor      ProcessExecutor
          |                   |
       Thread 1             Process 1
       Thread 2             Process 2
       Thread 3             Process 3
```

즉, Registry는 작업을 관리하고 Executor는 실제 작업을 실행하는 역할을 담당한다.

## 7. 핵심 정리

- `ThreadJobExecutor`는 동기 함수를 별도 스레드에서 실행하는 실행기다.
- 이벤트 루프의 블로킹을 방지하는 데 유용하다.
- `asyncio.to_thread()` 또는 `anyio.to_thread.run_sync()`로 구현할 수 있다.
- `CapacityLimiter`를 활용하면 동시 실행 스레드 수를 제한할 수 있다.
- CPU 중심 작업은 Process 기반 실행기가 더 적합할 수 있다.

### 참고 자료
- APScheduler 공식 문서: [https://apscheduler.readthedocs.io/](https://apscheduler.readthedocs.io/)
- APScheduler 확장 문서: [https://apscheduler.readthedocs.io/en/master/extending.html](https://apscheduler.readthedocs.io/en/master/extending.html)
- Python asyncio 공식 문서: [https://docs.python.org/3/library/asyncio-task.html](https://docs.python.org/3/library/asyncio-task.html)
- AnyIO 공식 문서: [https://anyio.readthedocs.io/](https://anyio.readthedocs.io/)

**참고:** LiveKit Agents에도 별도의 `ThreadJobExecutor` 클래스가 있다. 이 클래스는 단순히 동기 함수를 스레드에서 실행하는 수준을 넘어 Job 생명주기, 초기화, 종료, 상태 모니터링 및 IPC 통신까지 관리한다. 따라서 APScheduler의 `ThreadJobExecutor`와는 구현 목적과 구조가 다르다.

APScheduler 버전별 API 차이 명확히 구분하기동시성·병렬성 차이를 보강해 설명하기