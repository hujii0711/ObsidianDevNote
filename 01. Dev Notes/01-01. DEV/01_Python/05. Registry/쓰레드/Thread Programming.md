
파이썬에서 쓰레드(Thread) 프로그래밍은 `threading` 모듈을 사용하여 구현합니다.
여러 작업을 동시에 실행하거나, 시간이 오래 걸리는 작업을 백그라운드에서 처리할 때 유용합니다.
기본적인 쓰레드 생성부터 시작해서 실무에서 자주 사용하는 패턴까지 예제로 설명하겠습니다.

## 1. 기본적인 쓰레드 생성

`threading.Thread`를 사용하여 쓰레드를 생성하고 실행합니다.

```python
import threading
import time

def worker():
    for i in range(5):
        print(f"작업 진행: {i}")
        time.sleep(1)

# 쓰레드 생성
thread = threading.Thread(target=worker)

# 쓰레드 실행
thread.start()

# 메인 쓰레드에서 대기
thread.join()

print("프로그램 종료")
```

### 주요 메서드

| 메서드 | 설명 |
|---|---|
| `Thread()` | 쓰레드 객체 생성 |
| `start()` | 쓰레드 실행 |
| `join()` | 쓰레드 종료까지 대기 |
| `is_alive()` | 쓰레드 실행 여부 확인 |
| `name` | 쓰레드 이름 지정 |

## 2. 여러 개의 쓰레드 실행

여러 쓰레드를 생성하면 각각의 작업을 병렬적으로 진행할 수 있습니다.

```python
import threading
import time

def worker(name):
    for i in range(3):
        print(f"{name}: {i}")
        time.sleep(1)

threads = []

# 쓰레드 3개 생성
for i in range(3):
    thread = threading.Thread(
        target=worker,
        args=(f"Thread-{i}",)
    )
    threads.append(thread)
    thread.start()

# 모든 쓰레드 종료 대기
for thread in threads:
    thread.join()

print("모든 작업 완료")
```

실행결과:
```
Thread-0: 0
Thread-1: 0
Thread-2: 0
Thread-0: 1
Thread-1: 1
Thread-2: 1
Thread-0: 2
Thread-1: 2
Thread-2: 2
모든 작업 완료
```

`start()`를 호출하면 쓰레드가 실행되고, `join()`은 메인 쓰레드가 해당 작업의 완료를 기다리도록 합니다.

## 3. Thread 클래스 상속 방식

함수를 전달하는 방식 외에도 `Thread` 클래스를 상속받아 구현할 수 있습니다.

```python
import threading
import time

class Worker(threading.Thread):

    def __init__(self, name):
        super().__init__()
        self.name = name

    def run(self):
        for i in range(3):
            print(f"{self.name}: {i}")
            time.sleep(1)


# 쓰레드 생성 및 실행
t1 = Worker("Worker-1")
t2 = Worker("Worker-2")

t1.start()
t2.start()

t1.join()
t2.join()

print("작업 종료")
```

`run()` 메서드에 쓰레드가 수행할 작업을 정의합니다. 직접 `run()`을 호출하는 것이 아니라 `start()`를 호출해야 별도 쓰레드에서 실행됩니다.

## 4. 쓰레드 간 데이터 공유와 Lock

여러 쓰레드가 동일한 데이터를 동시에 변경하면 Race Condition(경쟁 상태)이 발생할 수 있습니다. 
이러한 문제를 방지하기 위해 `Lock`을 사용합니다. `Lock`을 사용하여 공유 자원에 대한 동시 접근을 제어합니다.

```python
import threading

counter = 0
lock = threading.Lock()

def worker():
    global counter

    for _ in range(100000):
        with lock:
            counter += 1

threads = []

for _ in range(5):
    t = threading.Thread(target=worker)
    threads.append(t)
    t.start()

for t in threads:
    t.join()

print("최종 결과:", counter)
```

실행 결과:
```text
최종 결과: 500000
```

>Lock의 동작 원리
```
Thread 1 진입 ▶︎ Lock 획득 및 공유 데이터 변경 ▶︎ Lock 해제 ▶︎ Thread 2 진입
```

`with lock:` 블록 안에서는 한 번에 하나의 쓰레드만 해당 임계 영역에 진입할 수 있습니다. 블록을 벗어나면 Lock이 자동으로 해제됩니다.

## 5. 쓰레드 종료 제어 (Event)

실행 중인 쓰레드를 외부에서 안전하게 종료하도록 요청하려면 `threading.Event`를 사용할 수 있습니다.

```python
import threading
import time

stop_event = threading.Event()

def worker():
    while not stop_event.is_set():
        print("작업 실행 중...")
        time.sleep(1)

    print("쓰레드 종료")

thread = threading.Thread(target=worker)
thread.start()

time.sleep(5)

# 종료 요청
stop_event.set()

thread.join()
print("프로그램 종료")
```

Python에서는 일반적으로 실행 중인 쓰레드를 강제로 종료하기보다 Event를 통해 종료를 요청하는 방식을 사용합니다.

## 6. Daemon Thread

데몬 쓰레드는 일반 쓰레드와 달리 모든 비데몬 쓰레드가 종료되면 프로세스 종료를 막지 않습니다.

```python
import threading
import time

def background_worker():
    while True:
        print("백그라운드 작업 실행")
        time.sleep(1)

thread = threading.Thread(
    target=background_worker,
    daemon=True
)

thread.start()
time.sleep(3)

print("메인 프로그램 종료")
```

주요 활용 사례:
- 백그라운드 모니터링
- 주기적인 상태 확인
- 로그 수집
- 보조적인 데이터 갱신

주의: 데몬 쓰레드는 프로세스 종료 시 작업이 완료되지 않아도 종료될 수 있으므로 중요한 데이터 저장 작업에는 적합하지 않습니다.

## 7. ThreadPoolExecutor 사용

실무에서는 쓰레드를 직접 생성하는 대신 `concurrent.futures.ThreadPoolExecutor`를 많이 사용합니다.
쓰레드 풀을 구성하고 작업을 등록하여 쓰레드 생성 및 관리를 단순화할 수 있습니다.

```python
from concurrent.futures import ThreadPoolExecutor
import time

def worker(number):
    print(f"작업 {number} 시작")
    time.sleep(2)

    return f"작업 {number} 완료"


# 최대 3개 쓰레드 사용
with ThreadPoolExecutor(max_workers=3) as executor:

    futures = []

    for i in range(5):
        future = executor.submit(worker, i)
        futures.append(future)

    # 결과 확인
    for future in futures:
        print(future.result())

print("모든 작업 종료")
```

### ThreadPoolExecutor 주요 API

| API | 설명 |
|---|---|
| `submit()` | 작업을 쓰레드 풀에 등록 |
| `map()` | 여러 작업에 동일한 함수를 적용 |
| `shutdown()` | 쓰레드 풀 종료 |
| `Future.result()` | 작업 결과 반환 및 완료 대기 |
| `Future.done()` | 작업 완료 여부 확인 |
| `Future.exception()` | 작업에서 발생한 예외 확인 |

## 8. 쓰레드 프로그래밍 방식 비교(어떤 방식을 사용해야 할까?)

| 방식 | 주요 목적 | 추천 상황 |
|---|---|---|
| `Thread` | 개별 쓰레드 실행 | 간단한 백그라운드 작업 |
| `Thread` 상속 | 쓰레드 작업 객체화 | 작업별 상태 관리 |
| `Lock` | 공유 데이터 보호 | 여러 쓰레드의 데이터 변경 |
| `Event` | 쓰레드 종료 제어 | 장기 실행 작업 |
| `Daemon` | 백그라운드 실행 | 보조 작업 |
| `ThreadPoolExecutor` | 쓰레드 풀 관리 | 다수의 작업 처리 |

## 9. 파이썬 쓰레드 프로그래밍 시 알아야 할 점

파이썬 쓰레드는 주로 I/O Bound 작업에 적합합니다.

| 작업 유형 | 예시 | 추천 방식 |
|---|---|---|
| I/O Bound | HTTP API 호출 | Thread |
| I/O Bound | 파일 읽기/쓰기 | Thread |
| I/O Bound | DB 조회 | Thread |
| CPU Bound | 이미지 처리 | Process |
| CPU Bound | 대규모 수학 연산 | Process |
특히 CPython에는 GIL(Global Interpreter Lock)이 있어 일반적인 환경에서는 여러 쓰레드가 Python 바이트코드를 동시에 실행하는 데 제한이 있습니다.
따라서 CPU 연산 중심 작업은 `multiprocessing` 또는 `ProcessPoolExecutor`를 고려하는 것이 좋습니다.
### GIL(Global Interpreter Lock)

일반적인 CPython 빌드에서는 GIL 때문에 여러 쓰레드가 Python 바이트코드를 동시에 실행하는 데 제한이 있습니다.

따라서 CPU 연산 중심 작업은 다음을 고려합니다.
- `multiprocessing`
- `ProcessPoolExecutor`

반면 네트워크 통신이나 파일 입출력처럼 대기 시간이 많은 작업은 쓰레드를 활용하면 효율적입니다.

## 10. 추천 학습 순서

1. `threading.Thread` — 쓰레드 생성 및 실행
2. `Lock`, `RLock` — 동기화와 공유 자원 보호
3. `Event`, `Semaphore` — 쓰레드 간 제어
4. `Queue` — 쓰레드 간 안전한 데이터 전달
5. `ThreadPoolExecutor` — 쓰레드 풀 관리
6. `multiprocessing` — 멀티프로세싱
7. `asyncio` — 비동기 프로그래밍

### 핵심 개념 정리

| 개념 | 설명 |
|---|---|
| Thread | 작업 실행 단위 |
| ThreadPoolExecutor | 쓰레드 관리 및 작업 실행 시스템 |
| Queue | 쓰레드 간 작업 및 데이터 전달 시스템 |
| Lock | 공유 자원 동시 접근 제어 |
| Event | 쓰레드 간 상태 및 종료 신호 전달 |
| Future | 비동기 작업의 결과와 실행 상태 관리 |

실무에서는 `Queue + ThreadPoolExecutor`를 조합하여 작업 생산자(Producer)와 소비자(Consumer)를 분리하는 구조를 많이 활용할 수 있습니다.
다음 단계로 `Queue + ThreadPoolExecutor`를 조합한 실무형 작업 처리 시스템을 이해하면 JobRegistry나 ThreadJobExecutor 같은 구조를 설계하는 데도 도움이 됩니다.