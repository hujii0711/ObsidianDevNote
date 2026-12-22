
`asyncio.create_task()`를 사용하면 코루틴 객체를 **이벤트 루프에 즉시 스케줄링되는 `Task` 객체로 감싸 백그라운드에서 진행**할 수 있고, 사용하지 않고 코루틴을 직접 `await`하면 **해당 코루틴이 끝날 때까지 현재 흐름이 멈춘 채 순차적으로 대기**하게 됩니다.

핵심 차이는 **동시 진행 시점**, **제어권(취소·상태 확인·나중에 `await`)**, 그리고 **가비지 컬렉션/예외 처리 방식**에 있습니다.

### 핵심 차이 비교

|**비교 항목**|**asyncio.create_task(coro) 사용**|**미사용 (await coro로 바로 대기)**|
|---|---|---|
|**스케줄링 시점**|호출 시점에 이벤트 루프에 등록되어 **이후 `await` 지점들에서 진행**|`await`를 만나는 순간 진입하고 **완료될 때까지 대기**|
|**동시 실행(겹침)**|다른 코루틴을 `await`하는 동안 **함께 진행 가능**|한 코루틴이 끝난 뒤 **다음 코루틴이 시작**|
|**반환 객체**|`asyncio.Task` (진행 제어·상태 확인 가능)|코루틴 실행 결과값(일반 코루틴 객체는 `await` 전까지 미실행)|
|**취소 및 상태 확인**|`task.cancel()`, `task.done()`, `task.result()` 가능|개별 취소 핸들이 없고 호출 흐름에 종속|
|**참조 미보관 시 주의**|참조를 버리면 이벤트 루프가 약한 참조로 GC할 수 있고 미처리 예외 경고가 뜰 수 있음|`await`하지 않은 코루틴은 종료 시 `"coroutine '...' was never awaited"` 경고 발생|

### 코드로 보는 실행 차이

#### 1. `create_task()` 미사용 — 순차 대기 (총 약 2초)

Python

```python
import asyncio
import time


async def fetch_item(name: str, delay: float) -> str:
  await asyncio.sleep(delay)
  return f"{name} 완료"


async def main() -> None:
  start = time.perf_counter()
  res1 = await fetch_item("A", 1.0)
  res2 = await fetch_item("B", 1.0)
  print(res1, res2, f"경과: {time.perf_counter() - start:.2f}s")


asyncio.run(main())
```

`fetch_item("A", 1.0)`이 끝나야 `fetch_item("B", 1.0)`이 시작되므로 전체 시간이 약 `2.0초` 걸립니다.

  

#### 2. `create_task()` 사용 — 겹쳐서 실행 후 결과 수집 (총 약 1초)


```python
import asyncio
import time


async def fetch_item(name: str, delay: float) -> str:
  await asyncio.sleep(delay)
  return f"{name} 완료"


async def main() -> None:
  start = time.perf_counter()
  t1 = asyncio.create_task(fetch_item("A", 1.0))
  t2 = asyncio.create_task(fetch_item("B", 1.0))
  # t1, t2가 대기하는 동안 다른 비동기 작업도 끼어들 수 있음
  res1 = await t1
  res2 = await t2
  print(res1, res2, f"경과: {time.perf_counter() - start:.2f}s")


asyncio.run(main())
```

`t1`과 `t2`를 먼저 태스크로 등록해 두었기 때문에 두 I/O 대기가 겹쳐 약 `1.0초` 만에 끝납니다. 또한 `t1`이 먼저 끝나면 `await t1`이 즉시 값을 돌려주고, 아직 안 끝난 `t2`만 마저 기다립니다.

### 실무에서 꼭 챙길 점

- **순서가 꼭 필요할 때**: 앞 단계의 결과값이 뒷 단계의 입력이라면 굳이 `create_task()`로 미리 띄울 필요 없이 `await step1()` 후 `await step2()`로 쓰는 편이 단순합니다.
    
- **백그라운드 태스크 참조 유지**: fire-and-forget 형태로 띄운 태스크의 참조를 변수나 `set`에 보관하지 않으면 실행 도중 가비지 컬렉션으로 회수될 수 있습니다. 완료된 태스크를 `set.discard`로 정리하는 `background_tasks = set()` 패턴을 자주 씁니다.
    
- **여러 태스크 묶음 관리**: 동시 실행할 태스크 수가 늘어나거나 한 작업 실패 시 나머지를 함께 정리해야 한다면 `asyncio.TaskGroup()`(Python 3.11+)이나 `asyncio.gather()`와 함께 쓰는 구조가 더 안전합니다.