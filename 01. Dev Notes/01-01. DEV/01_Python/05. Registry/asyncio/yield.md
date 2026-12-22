
Python의 `yield`는 함수에서 값을 반환하면서 함수의 실행 상태를 유지하는 문법입니다.

일반적인 `return`과 달리 값을 반환한 뒤 함수가 종료되지 않고, 다음 호출 시 이전에 실행을 중단했던 지점부터 다시 실행됩니다.

## **1. return과 yield의 차이**

### **return 사용**

```python
def get_data():
    return 10
    return 20
    return 30

result = get_data()

print(result)  # 10
```

- `return`을 만나면 함수가 종료됩니다.
    
- 이후 코드는 실행되지 않습니다.
    
- 한 번의 함수 호출에서 반환값은 하나입니다.
    

### **yield 사용**

```python
def get_data():
    yield 10
    yield 20
    yield 30

result = get_data()

print(next(result))  # 10
print(next(result))  # 20
print(next(result))  # 30
```

- `yield`를 만나면 값을 반환하고 실행을 일시 중단합니다.
    
- 다음 `next()` 호출 시 중단된 지점부터 실행합니다.
    
- 여러 값을 순차적으로 반환할 수 있습니다.
    

## **2. yield의 동작 원리**

**Generator 실행 흐름**
`get_data()` 호출

Generator 객체 생성
`next()` 호출

첫 번째 yield 실행
`yield 10`

값 반환 및 실행 중단
다시 next() 호출

`yield 20`
이전 중단 지점부터 실행

다시 next() 호출
`yield 30`

## **3. yield와 Generator**

`yield`를 사용하는 함수는 일반 함수와 달리 **Generator 함수**가 됩니다.

```python
def number_generator():
    yield 1
    yield 2
    yield 3


# Generator 객체 생성
generator = number_generator()

print(type(generator))
# <class 'generator'>
```

Generator 객체는 반복 가능한 객체이므로 `for` 문으로도 사용할 수 있습니다.

```python
for number in number_generator():
    print(number)

# 1
# 2
# 3
```

## **4. async def에서 사용하는 yield**

앞서 작성한 FastAPI 코드에서 사용한 `yield`는 일반 Generator와 조금 다릅니다.

```python
async def event_generator():

    for i in range(1, 4):

        data = {
            "progress": i * 30
        }

        yield data

        await asyncio.sleep(1)
```

여기서는 `async def`와 `yield`를 함께 사용했기 때문에 **Async Generator(비동기 제너레이터)** 가 생성됩니다.

일반 Generator와 Async Generator의 차이는 다음과 같습니다.

|구분|Generator|Async Generator|
|---|---|---|
|선언|`def`|`async def`|
|값 반환|`yield`|`yield`|
|다음 값 요청|`next()`|`__anext__()`|
|반복문|`for`|`async for`|
|비동기 대기|지원하지 않음|`await` 사용 가능|

비동기 Generator는 다음과 같이 소비할 수 있습니다.

```python
async for data in event_generator():
    print(data)
```

## **5. FastAPI SSE에서 yield가 중요한 이유**

앞서 작성한 SSE 코드를 다시 살펴보겠습니다.

```python
async def event_generator():

    for i in range(1, 11):

        data = {
            "progress": i * 10,
            "message": f"작업 진행 중: {i * 10}%"
        }

        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

        await asyncio.sleep(1)
```

실행 흐름은 다음과 같습니다.

1. `event_generator()` 호출로 Async Generator 객체 생성
    
2. FastAPI가 Generator에서 데이터를 하나씩 가져옴
    
3. `yield`에서 SSE 데이터 반환
    
4. FastAPI가 반환된 데이터를 HTTP 응답으로 전송
    
5. `await asyncio.sleep(1)`에서 비동기 대기
    
6. 다시 Generator를 실행하여 다음 `yield` 처리
    
7. 반복적으로 클라이언트에 데이터 전송
    

여기서 중요한 점은 `yield`가 데이터를 반환하고 실행을 중단한다는 것입니다. `await`는 비동기 작업이 완료될 때까지 해당 코루틴의 실행을 양보한다는 점에서 서로 역할이 다릅니다.

## **6. 핵심 정리**

|문법|핵심 역할|
|---|---|
|`return`|값을 반환하고 함수 종료|
|`yield`|값을 반환하고 실행 상태 유지|
|`await`|비동기 작업을 기다리며 실행 제어권 양보|
|`async def`|비동기 함수 또는 비동기 Generator 선언|

**기억할 점**

- `yield`는 Generator를 만드는 문법입니다.
    
- `yield`는 데이터를 하나씩 반환할 때 유용합니다.
    
- `async def + yield`는 Async Generator를 만듭니다.
    
- FastAPI의 `StreamingResponse`는 Async Generator를 이용해 데이터를 순차적으로 스트리밍할 수 있습니다.
    

특히 SSE, 대용량 파일 스트리밍, AI 에이전트의 실시간 응답 전달 등에 활용됩니다.