기존 문서의 API 목록은 유지하면서, 각 API가 **무엇을 하는지, 언제 사용하는지, 실제 코드에서 어떻게 동작하는지** 이해할 수 있도록 설명을 보완하겠습니다.

특히 Python 비동기 프로그래밍을 처음 학습하는 사람도 이해할 수 있도록 다음 원칙으로 정리했습니다.

- 전문 용어는 최대한 쉽게 풀어서 설명
- 비슷한 기능을 가진 API의 차이점 설명
- 간단한 실행 예제 추가
- 실무에서 사용하는 상황 설명
- Node.js의 Promise 및 비동기 처리 개념과 연결

# Python asyncio 주요 API 정리

## 1. asyncio란?

`asyncio`는 Python에서 비동기 프로그래밍을 지원하는 표준 라이브러리입니다.
일반적인 동기 방식에서는 하나의 작업이 끝날 때까지 다음 작업을 진행하지 않습니다.
반면 비동기 방식에서는 작업이 완료되기를 기다리는 동안 다른 작업을 실행할 수 있습니다.
예를 들어 다음과 같은 상황에서 유용합니다.
- API 서버에서 외부 API 호출
- 데이터베이스 조회
- 여러 파일의 비동기 읽기 및 쓰기
- 여러 HTTP 요청을 동시에 처리
- 네트워크 통신 및 소켓 처리

### 동기 방식과 비동기 방식 비교

**동기 방식**

```python
import time

def task(name):
    print(f"{name} 시작")
    time.sleep(2)
    print(f"{name} 종료")

task("작업 A")
task("작업 B")
```

실행 순서:

```
작업 A 시작
(2초 대기)
작업 A 종료
작업 B 시작
(2초 대기)
작업 B 종료
```

전체 실행 시간은 약 4초입니다.

**비동기 방식**

```python
import asyncio

async def task(name):
    print(f"{name} 시작")
    await asyncio.sleep(2)
    print(f"{name} 종료")

async def main():
    await asyncio.gather(
        task("작업 A"),
        task("작업 B")
    )

asyncio.run(main())
```

실행 순서:

```
작업 A 시작
작업 B 시작
(약 2초 대기)
작업 A 종료
작업 B 종료
```

전체 실행 시간은 약 2초입니다.

두 작업이 대기하는 동안 이벤트 루프가 다른 작업을 실행하기 때문입니다.

---

## 2. asyncio 모듈 함수

### 2.1 asyncio.run()

**최상위 비동기 함수를 실행하는 진입점입니다.**
`async def`로 정의한 함수는 호출하는 것만으로 실행되지 않고 Coroutine 객체를 반환합니다.
`asyncio.run()`은 이러한 코루틴을 실제로 실행할 수 있도록 이벤트 루프를 생성하고 실행한 다음 종료합니다.

```python
import asyncio

async def main():
    print("비동기 작업 실행")

asyncio.run(main())
```

실행 흐름:
```
asyncio.run()
      ↓
이벤트 루프 생성
      ↓
main() 코루틴 실행
      ↓
코루틴 완료
      ↓
이벤트 루프 정리 및 종료
```

**사용 시점**
- Python 비동기 프로그램의 시작점
- 일반적인 동기 코드에서 최상위 코루틴을 실행할 때

참고로 이미 실행 중인 이벤트 루프 안에서는 `asyncio.run()`을 다시 호출할 수 없습니다.

### 2.2 asyncio.create_task()

**코루틴을 Task 객체로 만들어 이벤트 루프에 실행하도록 예약합니다.**
일반적인 `await`는 해당 코루틴의 완료를 기다립니다.
반면 `create_task()`는 코루틴을 별도의 Task로 등록하고, 현재 코드가 계속 진행할 수 있도록 합니다.

```python
import asyncio

async def task():
    print("작업 시작")
    await asyncio.sleep(2)
    print("작업 종료")

async def main():
    task1 = asyncio.create_task(task())

    print("다른 작업 실행")

    await task1

asyncio.run(main())
```

실행 결과:
```
작업 시작
다른 작업 실행
(약 2초 대기)
작업 종료
```

**사용 시점**

- 여러 비동기 작업을 독립적으로 실행하고 싶을 때
- 작업을 먼저 예약하고 나중에 결과를 기다리고 싶을 때

`create_task()`가 반환하는 객체는 `asyncio.Task`입니다.

### 2.3 asyncio.gather()

**여러 비동기 작업을 함께 실행하고 모든 작업의 결과를 모아 반환합니다.**
여러 코루틴을 동시에 실행하고 완료될 때까지 기다려야 할 때 사용합니다.

```python
import asyncio

async def task(name, delay):
    await asyncio.sleep(delay)
    return f"{name} 완료"

async def main():
    results = await asyncio.gather(
        task("작업 A", 2),
        task("작업 B", 1),
        task("작업 C", 3)
    )

    print(results)

asyncio.run(main())
```

실행 결과:
```
['작업 A 완료', '작업 B 완료', '작업 C 완료']
```

작업은 대기 시간을 겹쳐서 처리하며 결과는 입력한 순서대로 반환됩니다.

**사용 시점**
- 여러 API를 동시에 호출할 때
- 여러 데이터베이스 조회 결과를 모을 때
- 여러 코루틴의 결과가 모두 필요한 경우

참고로 기본 설정에서는 작업 중 예외가 발생하면 예외가 호출자에게 전달됩니다. 나머지 작업까지 자동으로 모두 취소되는 것은 아닙니다.

### 2.4 asyncio.sleep()

**현재 실행 중인 코루틴을 지정한 시간 동안 일시 중단합니다.**
일반적인 `time.sleep()`과 달리 스레드 전체를 멈추지 않습니다.
대기하는 동안 이벤트 루프는 다른 비동기 작업을 실행할 수 있습니다.

```python
import asyncio

async def main():
    print("시작")

    await asyncio.sleep(2)

    print("2초 후 실행")

asyncio.run(main())
```

**사용 시점**
- 일정 시간 대기
- API 재요청 간격 조절
- 주기적인 비동기 작업 구현
- 테스트용 대기 시간 구현

### 2.5 asyncio.get_running_loop()

**현재 실행 중인 이벤트 루프 객체를 가져옵니다.**
이벤트 루프는 비동기 작업의 실행과 대기, 재개 등을 관리하는 실행 관리자입니다.

```python
import asyncio

async def main():
    loop = asyncio.get_running_loop()

    print(loop)

asyncio.run(main())
```

**사용 시점**
- 현재 이벤트 루프에 작업을 등록할 때
- Future 객체를 생성할 때
- 이벤트 루프의 기능을 직접 사용해야 할 때

실행 중인 이벤트 루프가 없으면 `RuntimeError`가 발생합니다.

### 2.6 asyncio.wait_for()

**비동기 작업에 최대 실행 대기 시간을 설정합니다.**
지정한 시간이 지나도록 작업이 완료되지 않으면 `TimeoutError`가 발생하고 기본적으로 해당 작업을 취소합니다.

```python
import asyncio

async def task():
    await asyncio.sleep(5)
    return "작업 완료"

async def main():
    try:
        result = await asyncio.wait_for(
            task(),
            timeout=2
        )
        print(result)

    except TimeoutError:
        print("작업 시간 초과")

asyncio.run(main())
```

실행 결과:
```
작업 시간 초과
```

**사용 시점**
- 외부 API 응답 시간 제한
- 데이터베이스 조회 시간 제한
- 무한 대기 방지

### 2.7 asyncio.shield()

**외부 작업의 취소가 내부 비동기 작업까지 전달되지 않도록 보호합니다.**
일반적으로 Task가 취소되면 해당 Task가 기다리는 내부 작업에도 취소가 전달될 수 있습니다.
`shield()`를 사용하면 내부 작업은 외부 Task의 취소로부터 보호됩니다.

```python
import asyncio

async def important_task():
    await asyncio.sleep(3)
    print("중요 작업 완료")

async def main():
    task = asyncio.create_task(important_task())

    try:
        await asyncio.wait_for(
            asyncio.shield(task),
            timeout=1
        )
    except TimeoutError:
        print("대기 시간 초과")

    await task

asyncio.run(main())
```

실행 흐름:
```
중요 작업 시작
      ↓
1초 경과
      ↓
대기 시간 초과
      ↓
내부 작업은 취소되지 않음
      ↓
3초 경과
      ↓
중요 작업 완료
```

**사용 시점**
- 취소되면 안 되는 중요한 작업
- 작업 결과 저장
- 중요한 백그라운드 처리

주의할 점은 `shield()`가 작업 자체를 무조건 완료시키는 것은 아니라는 것입니다. 작업을 별도로 관리하고 결과나 예외를 확인해야 합니다.

### 2.8 asyncio.to_thread()

**블로킹 방식의 동기 함수를 별도 스레드에서 실행합니다.**
Python의 비동기 함수 안에서 일반적인 동기 함수를 실행하면 이벤트 루프가 멈출 수 있습니다.
이때 `asyncio.to_thread()`를 사용하면 해당 함수를 별도 스레드에서 실행할 수 있습니다.

```python
import asyncio
import time

def blocking_task():
    time.sleep(3)
    return "동기 작업 완료"

async def main():
    result = await asyncio.to_thread(blocking_task)
    print(result)

asyncio.run(main())
```

**사용 시점**
- 기존 동기 라이브러리를 비동기 프로그램에서 사용할 때
- 블로킹 파일 작업
- 블로킹 I/O 작업
- 이벤트 루프가 멈추는 것을 방지하고 싶을 때

참고로 일반적인 CPU 연산을 빠르게 병렬 처리하기 위한 용도는 아닙니다.

---

## 3. asyncio 주요 클래스 및 타입

### 3.1 asyncio.Task

**실행하도록 예약된 코루틴의 상태와 결과를 관리하는 객체입니다.**
코루틴을 `asyncio.create_task()`에 전달하면 Task 객체가 생성됩니다.
Task는 코루틴의 실행 상태, 완료 여부, 결과 및 취소 등을 관리합니다.

```python
import asyncio

async def task():
    await asyncio.sleep(2)
    return "작업 완료"

async def main():
    task1 = asyncio.create_task(task())

    print(task1.done())  # False

    result = await task1

    print(result)        # 작업 완료
    print(task1.done())  # True

asyncio.run(main())
```

주요 기능:
- `done()` : 작업 완료 여부 확인
- `result()` : 완료된 작업의 결과 조회
- `exception()` : 작업에서 발생한 예외 조회
- `cancel()` : 작업 취소 요청
- `cancelled()` : 취소 완료 여부 확인

**사용 시점**
- 개별 비동기 작업의 상태 관리
- 백그라운드 작업 관리
- 작업 취소 및 결과 확인

### 3.2 asyncio.TaskGroup

**여러 Task를 하나의 그룹으로 묶어 관리하는 기능입니다.**
Python 3.11부터 제공됩니다.
여러 비동기 작업을 실행하고 모든 작업이 완료될 때까지 기다리는 구조를 쉽게 만들 수 있습니다.

```python
import asyncio

async def task(name):
    await asyncio.sleep(1)
    print(f"{name} 완료")

async def main():
    async with asyncio.TaskGroup() as group:
        group.create_task(task("작업 A"))
        group.create_task(task("작업 B"))
        group.create_task(task("작업 C"))

    print("모든 작업 완료")

asyncio.run(main())
```

실행 결과:
```
작업 A 완료
작업 B 완료
작업 C 완료
모든 작업 완료
```

**사용 시점**
- 여러 작업을 하나의 단위로 관리할 때
- 작업의 완료 시점을 명확하게 관리할 때
- 작업 중 예외가 발생하면 관련 작업을 함께 정리해야 할 때

`TaskGroup`은 하나의 작업에서 예외가 발생하면 다른 관련 작업에도 취소를 요청하고, 그룹을 종료하면서 예외를 `ExceptionGroup` 형태로 전달할 수 있습니다.

### 3.3 asyncio.Future

**나중에 완료될 비동기 작업의 결과를 나타내는 객체입니다.**
Future는 아직 결과가 준비되지 않은 상태에서 나중에 결과가 설정될 것임을 표현합니다.

```python
import asyncio

async def main():
    loop = asyncio.get_running_loop()

    future = loop.create_future()

    loop.call_later(2, future.set_result, "결과 도착")

    result = await future

    print(result)

asyncio.run(main())
```

실행 결과:
```
(2초 대기)
결과 도착
```

주요 상태:
```
PENDING
   ↓
결과 또는 예외 설정
   ↓
FINISHED
```

**사용 시점**
- 콜백 기반 비동기 코드를 await 방식으로 연결할 때
- 외부 이벤트가 발생할 때까지 대기할 때
- 비동기 작업의 완료 결과를 전달할 때

참고로 직접 Future를 만드는 것보다는 일반적으로 `asyncio.create_task()`를 사용해 코루틴을 실행하는 경우가 많습니다.

### 3.4 asyncio.Event

**여러 코루틴 사이에 신호를 전달하는 동기화 객체입니다.**
한쪽 코루틴이 특정 작업을 완료하면 Event를 설정하고, 다른 코루틴은 해당 신호가 전달될 때까지 기다릴 수 있습니다.

```python
import asyncio

async def worker(event):
    print("신호 대기 중")

    await event.wait()

    print("신호 수신! 작업 진행")

async def main():
    event = asyncio.Event()

    task = asyncio.create_task(worker(event))

    await asyncio.sleep(2)

    print("신호 전달")
    event.set()

    await task

asyncio.run(main())
```

실행 흐름:
```
Worker: 신호 대기
       ↓
Main: 2초 대기
       ↓
Main: event.set()
       ↓
Worker: 대기 종료 및 작업 진행
```

주요 메서드:
- `set()` : 이벤트를 설정하고 대기 중인 코루틴을 깨웁니다.
- `clear()` : 이벤트 상태를 초기화합니다.
- `wait()` : 이벤트가 설정될 때까지 대기합니다.
- `is_set()` : 이벤트 설정 여부를 확인합니다.

**사용 시점**
- 초기화 완료 신호 전달
- 작업 준비 완료 알림
- 여러 코루틴 사이의 상태 변경 통지

### 3.5 asyncio.Queue

**여러 코루틴 사이에서 데이터를 전달하는 비동기 큐입니다.**
일반적인 Queue와 마찬가지로 먼저 들어온 데이터가 먼저 나오는 FIFO 구조입니다.
다만 `asyncio.Queue`는 데이터가 없거나 큐가 가득 찬 경우 코루틴이 비동기적으로 대기할 수 있습니다.

```python
import asyncio

async def producer(queue):
    for i in range(3):
        await queue.put(f"작업 {i}")
        print(f"데이터 등록: 작업 {i}")

async def consumer(queue):
    for _ in range(3):
        item = await queue.get()
        print(f"데이터 처리: {item}")
        queue.task_done()

async def main():
    queue = asyncio.Queue()

    await asyncio.gather(
        producer(queue),
        consumer(queue)
    )

asyncio.run(main())
```

주요 메서드:
- `put()` : 큐에 데이터를 추가합니다.
- `get()` : 큐에서 데이터를 가져옵니다.
- `task_done()` : 가져온 작업의 처리가 끝났음을 알립니다.
- `join()` : 큐에 등록된 모든 작업이 처리될 때까지 기다립니다.
- `empty()` : 큐가 비어 있는지 확인합니다.
- `full()` : 큐가 가득 찼는지 확인합니다.

**사용 시점**
- 생산자(Producer)와 소비자(Consumer) 구조
- 비동기 작업 대기열
- 여러 작업자의 작업 분배
- 백그라운드 작업 처리

### 3.6 asyncio.TimerHandle

**이벤트 루프에 예약된 타이머 콜백을 나타내는 객체입니다.**
`loop.call_later()` 등을 호출하면 예약된 콜백을 관리하는 TimerHandle 객체를 반환합니다.

```python
import asyncio

def callback():
    print("3초 후 실행")

async def main():
    loop = asyncio.get_running_loop()

    handle = loop.call_later(3, callback)

    print("타이머 예약 완료")

    await asyncio.sleep(4)

asyncio.run(main())
```

주요 기능:
- `cancel()` : 예약된 콜백 취소
- `cancelled()` : 콜백 취소 여부 확인
- `when()` : 콜백이 실행될 예정인 시간 확인

**사용 시점**
- 일정 시간이 지난 뒤 콜백 실행
- 예약 작업 취소 및 관리
- 이벤트 루프 기반 타이머 처리

---

## 4. 이벤트 루프 주요 메서드

이벤트 루프는 비동기 작업의 실행 순서를 관리하고, 대기 중인 작업을 다시 실행하도록 조정하는 역할을 합니다.
일반적으로 `asyncio.run()`을 사용하면 이벤트 루프를 직접 관리할 필요가 없습니다.
다만 저수준 비동기 프로그래밍에서는 이벤트 루프의 메서드를 직접 사용하기도 합니다.

### 4.1 loop.create_future()

**현재 이벤트 루프에 연결된 Future 객체를 생성합니다.**

```python
import asyncio

async def main():
    loop = asyncio.get_running_loop()

    future = loop.create_future()

    future.set_result("작업 결과")

    print(await future)

asyncio.run(main())
```

**사용 시점**
- Future 객체를 직접 생성해야 할 때
- 콜백 기반 비동기 처리와 await를 연결할 때

### 4.2 loop.call_later()

**지정한 시간이 지난 후 특정 함수를 실행하도록 예약합니다.**

```python
import asyncio

def callback():
    print("2초 후 실행")

async def main():
    loop = asyncio.get_running_loop()

    loop.call_later(2, callback)

    await asyncio.sleep(3)

asyncio.run(main())
```

`asyncio.sleep()`과의 차이점:

- `asyncio.sleep()` : 현재 코루틴이 일정 시간 대기합니다.
- `loop.call_later()` : 일정 시간이 지난 뒤 실행할 콜백 함수를 예약합니다.

### 4.3 loop.call_soon_threadsafe()

**다른 스레드에서 이벤트 루프에 콜백을 안전하게 등록합니다.**
이벤트 루프는 일반적으로 하나의 스레드에서 실행됩니다.
따라서 다른 스레드에서 이벤트 루프의 작업을 직접 변경하면 문제가 발생할 수 있습니다.
이때 `call_soon_threadsafe()`를 사용하면 스레드 간 안전하게 콜백을 전달할 수 있습니다.

```python
import asyncio
import threading

def worker(loop):
    print("별도 스레드 실행")

    loop.call_soon_threadsafe(
        print,
        "이벤트 루프에 콜백 전달"
    )

async def main():
    loop = asyncio.get_running_loop()

    thread = threading.Thread(
        target=worker,
        args=(loop,)
    )

    thread.start()

    await asyncio.sleep(1)

    thread.join()

asyncio.run(main())
```

**사용 시점**
- 일반 스레드에서 비동기 이벤트 루프로 작업 전달
- 스레드 기반 작업의 결과를 이벤트 루프에 통지
- 동기 라이브러리와 비동기 프로그램 연결

---

## 5. 주요 객체 메서드

앞에서 살펴본 Task와 Future, Event, Queue 객체에서 자주 사용하는 메서드입니다.

### 5.1 asyncio.Event().wait()

이벤트가 설정될 때까지 현재 코루틴을 대기시킵니다.

```python
await event.wait()
```

이벤트가 설정되면 대기를 종료하고 다음 코드로 진행합니다.

### 5.2 asyncio.Queue().get()

큐에 데이터가 들어올 때까지 기다린 뒤 데이터를 가져옵니다.

```python
item = await queue.get()
```

큐가 비어 있으면 데이터가 추가될 때까지 비동기적으로 대기합니다.

### 5.3 Future.result()

Future가 완료된 후 저장된 결과를 가져옵니다.

```python
result = future.result()
```

주의할 점은 `result()`가 완료될 때까지 기다려 주는 메서드는 아니라는 것입니다.

아직 완료되지 않은 Future에 호출하면 `InvalidStateError`가 발생합니다.

일반적으로 비동기 코드에서는 다음처럼 사용하는 것이 좋습니다.

```python
result = await future
```

### 5.4 Future.done()

Future 또는 Task의 작업 완료 여부를 확인합니다.

```python
if future.done():
    print("작업 완료")
else:
    print("작업 진행 중")
```

작업이 정상적으로 완료되거나 예외 또는 취소로 종료된 경우 완료 상태가 됩니다.

### 5.5 Future.exception()

Future 또는 Task에서 발생한 예외 객체를 조회합니다.

```python
if future.done() and not future.cancelled():
    error = future.exception()

    if error:
        print("예외 발생:", error)
```

주의할 점은 작업이 완료되기 전에 호출하면 `InvalidStateError`가 발생한다는 것입니다.

---

## 6. 실무에서 자주 사용하는 API 조합

각 API를 개별적으로 이해하는 것도 중요하지만, 실제 프로젝트에서는 여러 API를 조합해서 사용합니다.

### 6.1 여러 API 동시 호출

외부 API를 여러 개 호출하고 모든 결과를 모으는 상황입니다.

```python
import asyncio

async def fetch_user():
    await asyncio.sleep(1)
    return {"user": "Kim"}

async def fetch_orders():
    await asyncio.sleep(2)
    return {"orders": [1, 2, 3]}

async def main():
    user, orders = await asyncio.gather(
        fetch_user(),
        fetch_orders()
    )

    print(user)
    print(orders)

asyncio.run(main())
```

주요 API: `asyncio.gather()`

### 6.2 백그라운드 작업 실행

요청 처리와 별개로 작업을 예약하고 나중에 결과를 확인하는 상황입니다.

```python
import asyncio

async def background_job():
    await asyncio.sleep(3)
    print("백그라운드 작업 완료")

async def main():
    task = asyncio.create_task(background_job())

    print("다른 작업 진행")

    await task

asyncio.run(main())
```

주요 API: `asyncio.create_task()`, `asyncio.Task`

### 6.3 작업 시간 제한

외부 서비스의 응답을 무한정 기다리지 않도록 제한하는 상황입니다.

```python
import asyncio

async def api_request():
    await asyncio.sleep(5)
    return "API 응답"

async def main():
    try:
        result = await asyncio.wait_for(
            api_request(),
            timeout=3
        )

        print(result)

    except TimeoutError:
        print("API 응답 시간 초과")

asyncio.run(main())
```

주요 API: `asyncio.wait_for()`

### 6.4 비동기 작업 대기열

작업을 큐에 등록하고 소비자가 하나씩 처리하는 상황입니다.

```python
import asyncio

async def producer(queue):
    for i in range(5):
        await queue.put(i)

async def consumer(queue):
    while True:
        item = await queue.get()

        try:
            print("작업 처리:", item)
        finally:
            queue.task_done()

async def main():
    queue = asyncio.Queue()

    consumer_task = asyncio.create_task(
        consumer(queue)
    )

    await producer(queue)
    await queue.join()

    consumer_task.cancel()

    try:
        await consumer_task
    except asyncio.CancelledError:
        pass

asyncio.run(main())
```

주요 API: `asyncio.Queue()`, `put()`, `get()`, `task_done()`, `join()`, `create_task()`

---

## 7. asyncio API 전체 요약

| API                          | 핵심 역할              | 주로 사용하는 상황 |
| ---------------------------- | ------------------ | ---------- |
| `asyncio.run()`              | 코루틴 실행             | 프로그램 시작    |
| `asyncio.create_task()`      | 코루틴을 Task로 예약      | 백그라운드 작업   |
| `asyncio.gather()`           | 여러 코루틴 실행 및 결과 수집  | 동시 API 호출  |
| `asyncio.sleep()`            | 비동기 대기             | 시간 지연      |
| `asyncio.get_running_loop()` | 실행 중인 이벤트 루프 조회    | 이벤트 루프 제어  |
| `asyncio.wait_for()`         | 시간 제한 설정           | 타임아웃       |
| `asyncio.shield()`           | 내부 작업 취소 보호        | 중요 작업 보호   |
| `asyncio.to_thread()`        | 동기 함수를 별도 스레드에서 실행 | 블로킹 작업 처리  |
| `asyncio.Task`               | 비동기 작업 상태 관리       | 작업 관리      |
| `asyncio.TaskGroup`          | 여러 Task 그룹 관리      | 구조화된 동시성   |
| `asyncio.Future`             | 미래의 결과 표현          | 저수준 비동기 연결 |
| `asyncio.Event`              | 신호 전달              | 작업 완료 알림   |
| `asyncio.Queue`              | 비동기 데이터 전달         | 작업 대기열     |
| `asyncio.TimerHandle`        | 예약된 타이머 관리         | 콜백 예약      |

---

## 8. Node.js와 asyncio 개념 비교

Node.js의 비동기 프로그래밍을 알고 있다면 다음과 같이 이해할 수 있습니다.

| Python asyncio          | Node.js                      | 개념           |
| ----------------------- | ---------------------------- | ------------ |
| Coroutine               | Promise를 반환하는 비동기 함수         | 비동기 작업       |
| `asyncio.run()`         | 최상위 실행 환경                    | 비동기 실행 진입점   |
| `asyncio.create_task()` | Promise 작업 시작과 유사            | 작업 예약        |
| `asyncio.gather()`      | `Promise.all()`              | 여러 작업의 결과 수집 |
| `asyncio.sleep()`       | `setTimeout()` 기반 Promise 대기 | 비동기 대기       |
| `asyncio.wait_for()`    | Promise.race() 기반 타임아웃 구현    | 시간 제한        |
| `asyncio.Queue`         | 직접 구현한 Async Queue           | 작업 대기열       |
| `asyncio.Event`         | 직접 구현한 이벤트 신호 객체             | 작업 간 신호 전달   |

두 환경 모두 비동기 작업을 효율적으로 처리하지만 내부 실행 구조와 세부 동작에는 차이가 있습니다.

특히 Python에서는 이벤트 루프가 코루틴을 관리하고, `await` 지점에서 실행을 양보하는 방식으로 다른 작업을 진행합니다.

**핵심적으로 기억할 개념은 다음과 같습니다.**

1. Coroutine은 실행할 비동기 작업을 나타냅니다.
2. Task는 Coroutine을 이벤트 루프에서 실행하도록 예약하고 관리합니다.
3. Future는 아직 완료되지 않은 결과를 나타냅니다.
4. Event는 코루틴 사이에 신호를 전달합니다.
5. Queue는 코루틴 사이에 데이터를 전달합니다.
6. Event Loop는 이러한 비동기 작업의 실행을 관리합니다.

**추가로 기억하면 좋은 점:** 실무에서 처음 익혀야 할 API는 `asyncio.run()`, `create_task()`, `gather()`, `sleep()`, `wait_for()`, `Queue()` 정도입니다. 나머지는 작업 취소, 스레드 연동, 저수준 이벤트 루프 제어가 필요한 상황에서 익히면 됩니다.