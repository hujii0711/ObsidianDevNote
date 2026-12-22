
기존 문서의 API 목록을 유지하면서 `Thread`, `Lock`, `Event`, `ThreadPoolExecutor`, `Future`의 역할과 사용 방법을 쉽게 이해할 수 있도록 보완하겠습니다.

특히 실무에서 자주 사용하는 **스레드 생성 → 작업 실행 → 작업 완료 대기 → 결과 확인 → 자원 정리** 흐름을 중심으로 정리했습니다. Node.js의 비동기 처리와도 비교할 수 있도록 마지막에 대응 개념을 추가했습니다.

# Python Thread 주요 API 정리

## 1. threading이란?

`threading`은 Python에서 하나의 프로세스 내부에 여러 스레드를 생성하고 관리할 수 있도록 지원하는 표준 라이브러리입니다.

스레드(Thread)는 프로그램 내부에서 실행되는 하나의 작업 흐름입니다.

하나의 프로세스에서 여러 스레드를 생성하면 서로 다른 작업을 동시에 진행할 수 있습니다.

예를 들어 다음과 같은 상황에서 활용할 수 있습니다.

- 여러 파일을 동시에 다운로드
- 외부 API를 여러 개 호출
- 데이터베이스 조회 작업
- 백그라운드 작업 처리
- 별도의 작업 스레드에서 오래 걸리는 I/O 작업 수행

### 프로세스와 스레드의 관계

```
Process
│
├── Main Thread
│   └── 메인 프로그램 실행
│
├── Worker Thread 1
│   └── 작업 A 실행
│
├── Worker Thread 2
│   └── 작업 B 실행
│
└── Worker Thread 3
    └── 작업 C 실행
```

하나의 프로세스 안에 여러 스레드가 존재하며, 같은 프로세스의 메모리와 자원을 공유합니다.

따라서 여러 스레드가 동일한 데이터에 접근할 때는 동기화가 필요합니다.

### Python Thread의 특징

Python의 일반적인 CPython 구현에는 GIL(Global Interpreter Lock)이 존재합니다.

GIL은 한 시점에 하나의 스레드만 Python 바이트코드를 실행하도록 제한하는 잠금 장치입니다.

따라서 다음과 같은 특징이 있습니다.

| 작업 유형      | Thread 활용 |
| ---------- | --------- |
| 네트워크 요청    | 효과적       |
| 파일 입출력     | 효과적       |
| 데이터베이스 조회  | 효과적       |
| 외부 API 호출  | 효과적       |
| 대규모 CPU 연산 | 제한적       |

CPU 연산을 병렬로 처리해야 한다면 `multiprocessing`이나 `ProcessPoolExecutor`를 고려할 수 있습니다.

---

## 2. threading 모듈 주요 API

### 2.1 threading.Thread

**새로운 스레드를 생성하는 클래스입니다.**
`Thread` 객체를 생성하면 별도의 작업을 수행할 스레드를 준비할 수 있습니다.
다만 객체를 생성했다고 해서 바로 작업이 실행되는 것은 아닙니다.
실제 실행을 위해서는 `start()`를 호출해야 합니다.

```python
import threading
import time

def worker():
    print("작업 스레드 시작")

    time.sleep(2)

    print("작업 스레드 종료")

thread = threading.Thread(target=worker)

thread.start()
thread.join()

print("메인 스레드 종료")
```

주요 생성 인자:

| 인자       | 설명             |
| -------- | -------------- |
| `target` | 스레드에서 실행할 함수   |
| `args`   | 함수에 전달할 위치 인자  |
| `kwargs` | 함수에 전달할 키워드 인자 |
| `daemon` | 데몬 스레드 여부      |
| `name`   | 스레드 이름         |

인자를 전달하는 예제:
```python
import threading

def worker(name, count):
    print(f"{name}: {count}")

thread = threading.Thread(
    target=worker,
    args=("작업 A", 10),
    name="worker-1",
    daemon=False
)

thread.start()
thread.join()
```

**사용 시점**
- 별도의 스레드에서 특정 함수를 실행하고 싶을 때
- 메인 프로그램과 백그라운드 작업을 분리할 때
- 스레드를 직접 생성하고 관리해야 할 때

### 2.2 Thread.start()

**생성한 스레드의 실행을 시작합니다.**
`Thread` 객체를 생성하는 것과 실제 작업을 실행하는 것은 별개입니다.
`start()`를 호출해야 운영체제의 스레드 실행이 시작됩니다.

```python
import threading

def worker():
    print("스레드 작업 실행")

thread = threading.Thread(target=worker)

thread.start()
```

실행 흐름:
```
Thread 객체 생성
      ↓
thread.start()
      ↓
별도 스레드 실행
      ↓
target 함수 실행
```

주의사항:
- 하나의 Thread 객체에서는 `start()`를 한 번만 호출할 수 있습니다.
- 종료된 Thread 객체를 다시 시작할 수 없습니다.
- `start()`는 작업이 완료될 때까지 기다리지 않습니다.

**사용 시점**
- 새로운 스레드에서 작업을 시작할 때

### 2.3 Thread.join()

**해당 스레드의 작업이 끝날 때까지 현재 스레드가 기다리도록 합니다.**
일반적으로 메인 스레드가 작업 스레드의 종료를 기다릴 때 사용합니다.

```python
import threading
import time

def worker():
    print("작업 시작")

    time.sleep(3)

    print("작업 종료")

thread = threading.Thread(target=worker)

thread.start()

print("메인 스레드 진행")

thread.join()

print("모든 작업 종료")
```

실행 흐름:
```
Main Thread
    │
    ├── thread.start()
    │       │
    │       └── Worker Thread 실행
    │
    ├── 메인 스레드 작업
    │
    ├── thread.join()
    │       │
    │       └── Worker 종료 대기
    │
    └── 다음 코드 실행
```

**사용 시점**
- 작업 스레드가 완료된 후 다음 작업을 진행해야 할 때
- 프로그램 종료 전에 작업 스레드가 끝났는지 확인할 때

참고로 `join(timeout=2)`처럼 제한 시간을 설정할 수도 있습니다.

### 2.4 Thread.run()

**스레드에서 실행할 실제 작업을 정의하는 메서드입니다.**
일반적으로 `Thread` 객체를 사용할 때 직접 호출하지 않습니다.
`start()`를 호출하면 내부적으로 별도 스레드에서 `run()`이 실행됩니다.

```python
import threading

class Worker(threading.Thread):

    def run(self):
        print("스레드 작업 실행")

thread = Worker()

thread.start()
thread.join()
```

다음 두 방식의 차이를 기억하면 됩니다.
```
thread.start()  # 별도 스레드에서 run() 실행

thread.run()    # 현재 스레드에서 일반 함수처럼 직접 실행
```

**사용 시점**
- Thread 클래스를 상속하여 실행 로직을 구현할 때
- 스레드 실행 동작을 사용자 정의할 때

일반적으로는 `target` 인자를 사용하는 방식이 더 간단합니다.

### 2.5 threading.Lock

**여러 스레드가 공유 데이터에 동시에 접근하지 못하도록 보호하는 잠금 객체입니다.**
여러 스레드가 같은 변수의 값을 변경하면 데이터가 예상과 다르게 변경될 수 있습니다.
이러한 문제를 Race Condition(경쟁 상태)이라고 합니다.
`Lock`을 사용하면 한 번에 하나의 스레드만 특정 코드 영역에 접근하도록 제한할 수 있습니다.

```python
import threading

counter = 0

lock = threading.Lock()

def worker():
    global counter

    for _ in range(10000):
        with lock:
            counter += 1

threads = []

for _ in range(5):
    thread = threading.Thread(target=worker)
    threads.append(thread)
    thread.start()

for thread in threads:
    thread.join()

print(counter)
```

실행 결과:
```
50000
```

`with lock:`을 사용하면 다음 작업을 자동으로 처리합니다.
```
Lock 획득
   ↓
임계 영역 실행
   ↓
Lock 자동 해제
```

주요 메서드:
- `acquire()` : 잠금 획득
- `release()` : 잠금 해제

**사용 시점**
- 여러 스레드가 동일한 변수에 접근할 때
- 공유 데이터의 동시 변경을 방지할 때
- 파일이나 자원에 대한 동시 접근을 제어할 때

### 2.6 threading.Event

**스레드 사이에 신호를 전달하기 위한 동기화 객체입니다.**
한 스레드에서 특정 작업이 완료되었음을 다른 스레드에 알려야 할 때 사용합니다.
예를 들어 백그라운드 작업을 종료하거나 특정 조건이 충족될 때까지 대기하는 상황에 활용할 수 있습니다.

```python
import threading
import time

stop_event = threading.Event()

def worker():
    while not stop_event.is_set():
        print("작업 실행 중")
        time.sleep(1)

    print("작업 종료")

thread = threading.Thread(target=worker)

thread.start()

time.sleep(3)

stop_event.set()

thread.join()
```

실행 흐름:
```
Main Thread
    │
    ├── Worker Thread 시작
    │
    ├── 3초 대기
    │
    └── stop_event.set()
             │
             ▼
       Worker 종료 신호 수신
             │
             ▼
       Worker Thread 종료
```

**사용 시점**
- 백그라운드 스레드 종료 요청
- 작업 시작 및 완료 신호 전달
- 특정 조건이 충족될 때까지 대기

### 2.7 Event.set()

**이벤트를 설정하여 대기 중인 스레드에 신호를 전달합니다.**

```python
event = threading.Event()

event.set()
```

이벤트가 설정되면 `wait()`로 대기하던 스레드들이 깨어납니다.
한 번 설정된 이벤트는 `clear()`를 호출하기 전까지 설정 상태를 유지합니다.

### 2.8 Event.is_set()

**현재 이벤트가 설정되어 있는지 확인합니다.**

```python
if event.is_set():
    print("이벤트 발생")
else:
    print("이벤트 대기 중")
```

주로 스레드의 반복 작업을 종료할지 확인하는 용도로 사용합니다.

### 2.9 Event.wait()

**이벤트가 설정될 때까지 현재 스레드를 대기시킵니다.**

```python
event = threading.Event()

event.wait()
```

시간 제한도 설정할 수 있습니다.

```python
result = event.wait(timeout=5)

if result:
    print("신호 수신")
else:
    print("5초 경과")
```

`wait()`는 이벤트가 설정되면 `True`, 타임아웃으로 종료되면 `False`를 반환합니다.

---

## 3. concurrent.futures 모듈

`concurrent.futures`는 여러 작업을 스레드 또는 프로세스 풀에서 실행하고 관리할 수 있도록 지원하는 표준 라이브러리입니다.
직접 `Thread` 객체를 만들고 관리하는 대신 작업을 제출하는 방식으로 사용할 수 있습니다.
대표적으로 다음 두 가지 실행기를 제공합니다.
- `ThreadPoolExecutor` : 스레드 풀 기반 작업 실행
- `ProcessPoolExecutor` : 프로세스 풀 기반 작업 실행

### 3.1 ThreadPoolExecutor

**미리 정해진 개수의 스레드를 생성하고 여러 작업을 재사용하여 실행하는 클래스입니다.**
매번 새로운 스레드를 생성하는 대신 스레드 풀에 작업을 제출하면 사용 가능한 스레드가 작업을 처리합니다.

```python
from concurrent.futures import ThreadPoolExecutor
import time

def worker(number):
    print(f"작업 {number} 시작")

    time.sleep(2)

    return f"작업 {number} 완료"

with ThreadPoolExecutor(max_workers=3) as executor:

    futures = [
        executor.submit(worker, i)
        for i in range(5)
    ]

    for future in futures:
        print(future.result())
```


주요 인자:

| 인자                   | 설명               |
| -------------------- | ---------------- |
| `max_workers`        | 동시에 실행할 최대 스레드 수 |
| `thread_name_prefix` | 생성할 스레드 이름의 접두사  |
| `initializer`        | 각 작업 스레드 초기화 함수  |
| `initargs`           | 초기화 함수에 전달할 인자   |

실행 구조:
```
ThreadPoolExecutor
│
├── Worker Thread 1
│
├── Worker Thread 2
│
└── Worker Thread 3

작업 제출
   ↓
작업 대기열
   ↓
사용 가능한 스레드가 작업 실행
   ↓
작업 완료
   ↓
다음 작업 실행
```

**사용 시점**
- 여러 I/O 작업을 동시에 실행할 때
- 다수의 작업을 일정한 스레드 수로 관리할 때
- 직접 Thread 객체를 반복 생성하는 것을 피하고 싶을 때

보충)
`with` 문, `ThreadPoolExecutor(max_workers=3)` 객체 생성, 그리고 `as executor` 이름 붙이기입니다.

##### 1. 각 부분의 의미

```python
with ThreadPoolExecutor(max_workers=3) as executor:
```

|부분|의미|
|---|---|
|`ThreadPoolExecutor(...)`|스레드 풀 객체를 만듭니다. 미리 만들어 둔 일꾼 스레드들에게 작업을 맡기는 관리자입니다.|
|`max_workers=3`|동시에 실행할 수 있는 스레드를 최대 3개로 정합니다.|
|`as executor`|만든 풀 객체를 `executor`라는 변수로 씁니다.|
|`with ... :`|블록이 끝나면 풀을 자동으로 정리(종료)해 줍니다.|

##### 2. `with` 문이 해 주는 일

`with`는 **컨텍스트 매니저** 문법입니다. 블록에 들어갈 때 `__enter__()`, 블록을 빠져나갈 때 `__exit__()`가 자동으로 호출됩니다. `ThreadPoolExecutor`의 `__exit__()`는 `shutdown(wait=True)`를 호출합니다. 그래서 다음 두 가지가 보장됩니다.

- 제출한 작업이 **모두 끝날 때까지 기다린 뒤** 블록을 빠져나갑니다.
- 스레드 자원을 확실히 정리합니다. 블록 안에서 예외가 나도 마찬가지입니다.

`with`를 쓰지 않으면 아래처럼 직접 정리해야 합니다.

```python
executor = ThreadPoolExecutor(max_workers=3)
try:
    futures = [executor.submit(worker, i) for i in range(5)]
    for future in futures:
        print(future.result())
finally:
    executor.shutdown(wait=True)   # with가 자동으로 해 주는 부분
```

파일을 열 때 쓰는 `with open(...) as f:`와 같은 원리입니다. 그쪽은 파일 닫기를 자동으로 해 주고, 이쪽은 스레드 풀 종료를 자동으로 해 줍니다.

##### 3. 블록 안 코드의 실행 흐름

- `executor.submit(worker, i)`는 작업을 풀에 넣고 **즉시** `Future` 객체를 돌려줍니다. Future는 "나중에 결과가 들어올 상자"입니다.
- 작업은 5개인데 스레드가 3개뿐이라서 이렇게 진행됩니다.
    - 0초: 작업 0, 1, 2 시작
    - 약 2초: 0~2가 끝나면 작업 3, 4 시작
    - 약 4초: 모두 완료
- `future.result()`는 해당 작업이 끝날 때까지 기다렸다가 반환값을 줍니다. Future를 리스트 순서대로 꺼내므로 결과도 0→4 순서로 출력됩니다.

그래서 순서대로 하면 10초 걸릴 일이 약 4초 만에 끝납니다.

##### 참고: 들여쓰기

올려 주신 코드는 들여쓰기가 빠져 있어서 그대로 실행하면 `IndentationError`가 납니다. 올바른 형태는 다음과 같습니다.

```python
from concurrent.futures import ThreadPoolExecutor
import time

def worker(number):
    print(f"작업 {number} 시작")
    time.sleep(2)
    return f"작업 {number} 완료"

with ThreadPoolExecutor(max_workers=3) as executor:
    futures = [executor.submit(worker, i) for i in range(5)]
    for future in futures:
        print(future.result())
```

끝나는 순서대로 결과를 받고 싶다면 `for future in futures:` 대신 `concurrent.futures.as_completed(futures)`를 쓰면 됩니다.


### 3.2 ThreadPoolExecutor.submit()

**실행할 함수를 스레드 풀에 제출하고 Future 객체를 반환합니다.**
`submit()`은 작업을 제출한 후 결과를 기다리지 않고 Future를 반환합니다.
따라서 작업을 제출한 뒤 다른 작업을 진행할 수 있습니다.
```python
from concurrent.futures import ThreadPoolExecutor
import time

def worker(number):
    time.sleep(2)
    return number * 10

with ThreadPoolExecutor(max_workers=3) as executor:

    future1 = executor.submit(worker, 1)
    future2 = executor.submit(worker, 2)

    print("작업 제출 완료")

    result1 = future1.result()
    result2 = future2.result()

    print(result1)
    print(result2)
```

실행 흐름:
```
executor.submit(worker, 1)
          ↓
       Future 1 반환

executor.submit(worker, 2)
          ↓
       Future 2 반환

다른 코드 실행 가능
          ↓
future.result()
          ↓
작업 완료 대기 및 결과 확인
```

**사용 시점**
- 스레드 풀에 작업을 등록할 때
- 작업을 먼저 제출하고 나중에 결과를 확인할 때
- 여러 작업의 실행 상태를 개별적으로 관리할 때

### 3.3 ThreadPoolExecutor.shutdown()

**스레드 풀에 새로운 작업을 받지 않도록 하고 기존 작업을 정리합니다.**

```python
executor.shutdown()
```

주요 인자:

| 인자                    | 설명                  |
| --------------------- | ------------------- |
| `wait=True`           | 기존 작업이 종료될 때까지 기다림  |
| `cancel_futures=True` | 아직 시작하지 않은 대기 작업 취소 |

예제:
```python
executor.shutdown(
    wait=True,
    cancel_futures=True
)
```

일반적으로는 다음과 같이 `with` 문을 사용하는 것이 편리합니다.

```python
with ThreadPoolExecutor(max_workers=3) as executor:
    executor.submit(worker)
```

`with` 블록을 빠져나갈 때 실행기가 자동으로 정리됩니다.
참고로 기본 `shutdown(wait=True)`는 실행 중인 작업이 완료될 때까지 기다립니다.

---

## 4. Future 객체

`Future`는 스레드 풀에 제출한 작업의 실행 상태와 결과를 관리하는 객체입니다.
작업을 제출하면 즉시 결과가 반환되는 것이 아니라 Future 객체가 반환됩니다.
이 Future를 통해 나중에 작업 결과를 확인할 수 있습니다.

```
executor.submit()
       ↓
   Future 생성
       ↓
   작업 실행 중
       ↓
   작업 완료
       ↓
   결과 또는 예외 저장
       ↓
   Future로 결과 확인
```

### 4.1 Future.result()

**작업이 완료될 때까지 기다린 후 결과를 반환합니다.**

```python
result = future.result()
```

아직 작업이 끝나지 않았다면 현재 스레드는 결과가 나올 때까지 대기합니다.

시간 제한도 지정할 수 있습니다.

```python
result = future.result(timeout=5)
```

5초 안에 완료되지 않으면 `TimeoutError`가 발생합니다.
주의할 점은 `result(timeout=5)`의 타임아웃이 작업 자체를 취소하지는 않는다는 것입니다.

### 4.2 Future.done()

**작업이 완료되었는지 확인합니다.**

```python
if future.done():
    print("작업 완료")
else:
    print("작업 진행 중")
```

작업이 정상적으로 끝났거나 예외 또는 취소로 종료된 경우에도 `True`를 반환합니다.

### 4.3 Future.exception()

**작업 중 발생한 예외를 조회합니다.**

```python
if future.done():
    error = future.exception()

    if error is not None:
        print("작업 실패:", error)
```

예외가 발생하지 않았다면 `None`을 반환합니다.

아직 작업이 완료되지 않았다면 `result()`와 마찬가지로 대기하거나 상태 오류가 발생할 수 있으므로 먼저 완료 여부를 확인하는 것이 좋습니다.

---

## 5. 실무에서 자주 사용하는 API 조합

### 5.1 Thread 직접 생성 및 실행

가장 기본적인 스레드 실행 방식입니다.

```python
import threading
import time

def worker(number):
    print(f"작업 {number} 시작")
    time.sleep(2)
    print(f"작업 {number} 완료")

thread = threading.Thread(
    target=worker,
    args=(1,),
    daemon=False
)

thread.start()

thread.join()

print("모든 작업 종료")
```

주요 API:
- `threading.Thread()`
- `Thread.start()`
- `Thread.join()`

### 5.2 여러 Thread 생성 및 관리

여러 작업을 별도 스레드에서 실행하는 방식입니다.

```python
import threading
import time

def worker(number):
    print(f"작업 {number} 시작")
    time.sleep(2)
    print(f"작업 {number} 완료")

threads = []

for i in range(5):
    thread = threading.Thread(
        target=worker,
        args=(i,)
    )

    threads.append(thread)
    thread.start()

for thread in threads:
    thread.join()

print("전체 작업 완료")
```

모든 스레드를 시작한 후 각각 `join()`을 호출하여 종료를 기다립니다.

### 5.3 ThreadPoolExecutor로 작업 실행

여러 작업을 스레드 풀에서 관리하는 방식입니다.

```python
from concurrent.futures import ThreadPoolExecutor

def worker(number):
    return number * 10

with ThreadPoolExecutor(max_workers=3) as executor:

    futures = [
        executor.submit(worker, i)
        for i in range(5)
    ]

    for future in futures:
        print(future.result())
```

직접 Thread 객체를 생성하고 관리하는 것보다 코드가 간결합니다.

### 5.4 작업 완료 순서대로 결과 처리

`as_completed()`를 사용하면 작업이 완료되는 순서대로 Future를 가져올 수 있습니다.

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

def worker(number):
    time.sleep(number)
    return f"작업 {number} 완료"

with ThreadPoolExecutor(max_workers=3) as executor:

    futures = [
        executor.submit(worker, i)
        for i in [3, 1, 2]
    ]

    for future in as_completed(futures):
        print(future.result())
```

작업을 제출한 순서가 아니라 실제 완료된 순서대로 결과를 처리합니다.

**사용 시점**
- 작업별 실행 시간이 서로 다를 때
- 먼저 완료된 작업부터 결과를 처리하고 싶을 때
- 작업 결과를 실시간으로 수집할 때

### 5.5 Event를 활용한 스레드 종료

백그라운드에서 반복 실행되는 스레드에 종료 신호를 전달하는 방식입니다.

```python
import threading
import time

stop_event = threading.Event()

def worker():
    while not stop_event.wait(timeout=1):
        print("백그라운드 작업 실행")

    print("백그라운드 작업 종료")

thread = threading.Thread(target=worker)

thread.start()

time.sleep(3)

stop_event.set()

thread.join()
```

`Event.wait(timeout=1)`은 이벤트가 설정되면 즉시 깨어나고, 설정되지 않았다면 최대 1초 동안 대기합니다.

이 방식은 반복 작업에서 종료 신호를 주기적으로 확인하는 데 유용합니다.

---

## 6. Python Thread API 전체 요약

| API                  | 핵심 역할         | 사용 목적       |
| -------------------- | ------------- | ----------- |
| `threading.Thread`   | 스레드 생성        | 별도 실행 흐름 생성 |
| `Thread.start()`     | 스레드 실행        | 작업 시작       |
| `Thread.join()`      | 스레드 종료 대기     | 작업 완료 확인    |
| `Thread.run()`       | 스레드 실행 로직     | 실행 동작 정의    |
| `threading.Lock`     | 공유 자원 잠금      | 동시 접근 방지    |
| `threading.Event`    | 스레드 간 신호 전달   | 종료 및 상태 통지  |
| `Event.set()`        | 이벤트 설정        | 신호 전달       |
| `Event.is_set()`     | 이벤트 상태 확인     | 상태 검사       |
| `Event.wait()`       | 이벤트 대기        | 신호 수신 대기    |
| `ThreadPoolExecutor` | 스레드 풀 관리      | 다수 작업 실행    |
| `submit()`           | 작업 제출         | 비동기 작업 등록   |
| `Future.result()`    | 결과 조회         | 작업 완료 대기    |
| `Future.done()`      | 완료 여부 확인      | 작업 상태 검사    |
| `Future.exception()` | 예외 조회         | 오류 확인       |
| `shutdown()`         | 스레드 풀 종료      | 자원 정리       |
| `as_completed()`     | 완료된 Future 순회 | 완료 순서대로 처리  |

---

## 7. Node.js와 Python Thread 개념 비교

Node.js의 비동기 처리와 Python Thread의 차이를 이해하면 두 환경의 실행 모델을 구분하기 쉽습니다.

| Python               | Node.js                  | 개념         |
| -------------------- | ------------------------ | ---------- |
| `threading.Thread`   | `worker_threads.Worker`  | 별도 스레드 생성  |
| `Thread.start()`     | Worker 생성 및 실행           | 작업 시작      |
| `Thread.join()`      | Worker의 `exit` 이벤트 대기    | 작업 종료 대기   |
| `threading.Lock`     | 직접 구현한 Mutex 또는 라이브러리    | 공유 자원 잠금   |
| `threading.Event`    | 직접 구현한 신호 객체             | 상태 및 종료 신호 |
| `ThreadPoolExecutor` | `worker_threads` 기반 작업 풀 | 스레드 풀      |
| `executor.submit()`  | 작업 큐에 작업 등록              | 작업 제출      |
| `Future.result()`    | Promise 결과 대기와 유사        | 결과 조회      |
| `Future.done()`      | Promise 상태를 직접 관리하는 구조   | 완료 여부 확인   |

주의할 점은 Node.js의 일반적인 `async/await`는 별도 스레드를 생성하는 기능이 아니라는 것입니다.

Python의 `asyncio`와 Node.js의 Promise 기반 비동기 처리는 I/O 대기를 효율적으로 처리한다는 점에서 비슷하지만, `threading.Thread`와 `worker_threads.Worker`는 별도 실행 스레드를 생성한다는 점에서 구분됩니다.

---

## 8. Thread와 ThreadPoolExecutor 선택 기준

두 방식 모두 스레드를 사용하지만 작업을 관리하는 방법에 차이가 있습니다.

| 비교 항목    | threading.Thread  | ThreadPoolExecutor     |
| -------- | ----------------- | ---------------------- |
| 스레드 생성   | 직접 생성             | 실행기가 관리                |
| 작업 제출    | 직접 실행 함수 지정       | `submit()`             |
| 작업 결과    | 별도 변수 및 공유 객체로 관리 | Future로 관리             |
| 동시 실행 개수 | 직접 관리             | `max_workers`로 제한      |
| 작업 완료 대기 | `join()`          | `Future.result()`      |
| 자원 정리    | 직접 관리             | `shutdown()` 또는 `with` |
| 적합한 상황   | 개별 장기 실행 스레드      | 여러 독립적인 작업 처리          |

**실무 권장 기준**
- 개별 백그라운드 스레드가 필요하면 `threading.Thread`
- 여러 작업을 일정한 개수의 스레드로 처리하려면 `ThreadPoolExecutor`
- 스레드 간 종료 신호가 필요하면 `threading.Event`
- 공유 데이터의 동시 접근을 막으려면 `threading.Lock`
- 작업 결과와 예외를 개별적으로 관리하려면 `Future`


### **핵심적으로 구분해야 할 개념**

특히 다음 세 가지를 구분하면 Python의 스레드 처리 구조를 쉽게 이해할 수 있습니다.

| 구분                   | 역할                      |
| -------------------- | ----------------------- |
| `Thread`             | 실제 작업을 실행하는 스레드         |
| `ThreadPoolExecutor` | 스레드와 작업을 관리하는 실행기       |
| `Future`             | 제출한 작업의 상태와 결과를 관리하는 객체 |

그리고 이전에 살펴본 프로젝트 자체 API인 `JobRegistry`, `ThreadJobExecutor`는 이 표준 라이브러리 위에 작업 등록, 실행, 상태 관리 등의 기능을 추가한 상위 추상화로 이해하면 됩니다.