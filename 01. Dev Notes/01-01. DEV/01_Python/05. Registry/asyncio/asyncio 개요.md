`asyncio`는 파이썬 표준 라이브러리로, **단일 스레드** 환경에서 `async`와 `await` 문법을 사용해 동시성(Concurrency)을 구현하는 비동기 I/O 프레임워크입니다. 네트워크 요청, 파일 I/O, 데이터베이스 조회처럼 대기 시간이 긴 작업이 많을 때 스레드를 늘리지 않고도 효율적으로 여러 작업을 번갈아 처리할 수 있습니다.

## 핵심 구성 요소

- **코루틴(Coroutine):** `async def`로 정의하는 함수입니다. 호출 시 바로 실행되지 않고 코루틴 객체를 반환하며, `await`를 만나면 제어권을 일시 양보하고 I/O가 완료되면 이어서 실행됩니다.
    
- **이벤트 루프(Event Loop):** 등록된 코루틴과 태스크의 상태를 감시하며, 준비된 작업을 실행하고 대기 중인 I/O 이벤트를 스케줄링하는 핵심 엔진입니다. `asyncio.run()`으로 시작하고 관리합니다.
    
- **태스크(Task):** 코루틴을 이벤트 루프에 예약해 동시 실행 단위로 감싼 객체입니다. `asyncio.create_task()`로 만들며, `asyncio.gather()`나 `asyncio.TaskGroup`으로 여러 태스크를 함께 실행할 수 있습니다.
    

## 기본 코드 예제

```python
import asyncio


async def fetch_data(name: str, delay: float) -> str:
    print(f"{name}: 요청 시작")
    await asyncio.sleep(delay)  # 블로킹 없이 다른 작업에 제어권 양보
    print(f"{name}: 응답 완료")
    return f"{name} 결과"


async def main() -> None:
    # 두 작업을 동시에 실행하므로 총 소요 시간은 약 1.5초
    results = await asyncio.gather(
        fetch_data("API-A", 1.5),
        fetch_data("API-B", 1.0),
    )
    print(results)


if __name__ == "__main__":
    asyncio.run(main())
```

## 언제 쓰고, 언제 피해야 할까?

|**구분**|**asyncio 적합**|**대안 필요 (threading / multiprocessing)**|
|---|---|---|
|**주요 병목**|네트워크 호출, 웹 크롤링, 비동기 웹 서버, 다중 소켓 처리|이미지/영상 처리, 암호화, 대규모 연산 등 **CPU 바운드** 작업|
|**실행 모델**|단일 스레드 협력적 멀티태스킹|멀티스레드(I/O) 또는 멀티프로세스(CPU 병렬 연산)|
|**주의점**|동기식 블로킹 호출(`time.sleep`, 일반 `requests`)을 섞어 쓰면 전체 루프가 멈춤|스레드 경합(`threading`) 또는 프로세스 간 직렬화 비용(`multiprocessing`)|

## 실전 활용 팁

1. **비동기 전용 라이브러리 사용:** HTTP 요청에는 `httpx`나 `aiohttp`, 비동기 파일/DB 작업에는 각 환경에 맞는 비동기 드라이버를 사용하는 것이 좋습니다.
    
2. **동기 함수 격리:** 어쩔 수 없이 동기식 블로킹 함수나 CPU 연산을 호출해야 한다면 `await asyncio.to_thread(func, ...)`으로 별도 스레드에 넘겨 이벤트 루프 지연을 막을 수 있습니다.
    
3. **구조화된 동시성:** 여러 작업을 묶어 실행할 때는 예외 전파와 취소 정리가 깔끔한 `asyncio.TaskGroup` 활용을 고려해 보세요.