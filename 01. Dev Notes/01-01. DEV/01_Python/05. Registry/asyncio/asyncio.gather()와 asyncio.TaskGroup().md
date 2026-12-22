
`asyncio.gather()`와 `asyncio.TaskGroup()` 모두 여러 비동기 작업을 동시에 실행하지만, **실패 시 형제 작업 취소 여부**, **예외 전파 방식**, 작업 수명 관리(구조적 동시성)에서 핵심적인 차이가 있습니다.

- **`asyncio.gather()`**: 전달한 코루틴/어웨이터블의 **결과를 입력 순서대로 리스트로 모으는 함수**입니다. 기본적으로 한 작업이 예외를 일으키면 첫 예외를 호출자에게 즉시 올리면서도 **나머지 작업은 자동으로 취소하지 않습니다**.

- **`asyncio.TaskGroup()`** (Python 3.11+): `async with` 블록으로 관련 작업의 생성과 종료를 함께 관리하는 **구조적 동시성** API입니다. 한 작업이 일반 예외로 실패하면 **나머지 실행 중인 작업을 취소하고 정리가 끝날 때까지 기다린 뒤, 예외들을 `ExceptionGroup`으로 묶어 전달**합니다.

### 핵심 차이 비교

|**비교 항목**|**asyncio.gather()**|**asyncio.TaskGroup()**|
|---|---|---|
|**도입 버전**|초기 `asyncio`부터 지원|Python 3.11 이상|
|**주된 목적**|작업 결과를 입력 순서대로 수집|작업 수명과 실패 경계를 블록 단위로 관리|
|**사용 형태**|`await asyncio.gather(*aws)`|`async with asyncio.TaskGroup() as tg:` + `tg.create_task()`|
|**한 작업 실패 시**|기본(`return_exceptions=False`)에서 첫 예외 즉시 전파, **나머지는 계속 실행**|**나머지 미완료 작업 취소** → 종료 대기|
|**예외 형태**|단일 예외(첫 번째 예외) 또는 `return_exceptions=True` 시 결과 리스트에 예외 포함|블록 종료 시 `ExceptionGroup`으로 묶어서 발생|
|**결과 조회**|`await gather(...)` 반환 리스트에서 직접 획득|블록 종료 후 각 `Task` 객체의 `task.result()`로 조회|

### 코드로 보는 동작 차이

#### 1. `asyncio.gather()` — 실패해도 다른 작업이 남음

```python
import asyncio


async def job(name: str, delay: float, fail: bool = False) -> str:
  await asyncio.sleep(delay)
  if fail:
    raise RuntimeError(f"{name} 실패")
  return f"{name} 완료"


async def main() -> None:
  try:
    results = await asyncio.gather(
        job("A", 0.2, fail=True),
        job("B", 0.5),
    )
    print(results)
  except RuntimeError as e:
    print("예외 발생:", e)
  await asyncio.sleep(0.5)  # B가 취소되지 않고 끝까지 실행되는지 확인


asyncio.run(main())
```

`A`가 `0.2초` 만에 실패해도 `B`는 취소되지 않고 계속 진행됩니다. 실패한 작업과 무관하게 각자 결과를 내야 하거나, `return_exceptions=True`로 성공과 실패를 한 리스트에 모아 다루고 싶을 때 적합합니다.

#### 2. `asyncio.TaskGroup()` — 하나가 실패하면 나머지를 취소하고 정리 대기

```python
import asyncio


async def job(name: str, delay: float, fail: bool = False) -> str:
  await asyncio.sleep(delay)
  if fail:
    raise RuntimeError(f"{name} 실패")
  return f"{name} 완료"


async def main() -> None:
  try:
    async with asyncio.TaskGroup() as tg:
      t1 = tg.create_task(job("A", 0.2, fail=True))
      t2 = tg.create_task(job("B", 0.5))
    print(t1.result(), t2.result())
  except* RuntimeError as eg:
    print("묶인 예외:", eg.exceptions)


asyncio.run(main())
```

`A`가 실패하는 순간 `TaskGroup`이 `B`에 취소를 요청하고, `B`의 정리(`finally` 등)가 끝날 때까지 기다린 뒤 `ExceptionGroup`을 발생시킵니다. Python 3.11+에서는 `except*` 구문으로 그룹 내 특정 예외만 골라 처리할 수 있습니다.

### 실무 선택 기준과 주의점

- **`TaskGroup`을 쓰면 좋은 경우**: 한 요청이나 파이프라인 단계를 구성하는 작업들이라 **일부가 실패하면 전체를 중단**해야 할 때, 그리고 `async with`로 작업의 시작과 끝을 명확히 묶고 싶을 때입니다. 코루틴 내부에서 `asyncio.CancelledError`를 잡았다면 리소스를 정리한 뒤 반드시 다시 `raise`해야 그룹의 정상적인 취소·종료 흐름을 해치지 않습니다.

- **`gather()`를 쓰면 좋은 경우**: 작업들이 서로 독립적이어서 일부가 실패해도 나머지 결과를 받아야 할 때, 입력 순서대로 결과 리스트가 필요할 때, 또는 `return_exceptions=True`가 필요한 상황입니다. `gather()` 자체가 취소되면 미완료 어웨이터블도 취소되지만, 이미 예외를 내보내 완료된 `gather`에 뒤늦게 `.cancel()`을 호출해도 남은 작업은 취소되지 않습니다.

- **공통점**: 두 방식 모두 동시 실행 개수를 자동으로 제한하지 않으므로, 외부 API 호출이나 DB 부하를 제어하려면 `asyncio.Semaphore` 등을 함께 사용해야 합니다.