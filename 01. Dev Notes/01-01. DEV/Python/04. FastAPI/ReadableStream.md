
Next.js 예제에서 `ReadableStream`, `TextEncoder`, `controller.enqueue()` 등이 등장하기 때문에 HTML에서 구현했던 SSE보다 복잡해 보입니다.

그런데 중요한 점은 **ReadableStream은 SSE를 구현하는 필수 기술이 아니라, Next.js가 SSE 서버 역할을 할 때 사용하는 스트리밍 기술**이라는 것입니다.

## **1. 왜 ReadableStream이 등장할까?**

먼저 SSE 통신 구조를 두 가지로 구분해야 합니다.

**방식 A. Next.js가 SSE 서버인 경우**

Browser

⬇️

Next.js Route Handler
ReadableStream

**방식 B. FastAPI가 SSE 서버인 경우**

Browser / Next.js Client
EventSource

⬇️

FastAPI
StreamingResponse + yield

방식 A에서는 Next.js가 HTTP 스트리밍 응답을 직접 만들어야 합니다.

따라서 `ReadableStream`을 사용하는 것입니다.

방식 B에서는 FastAPI가 이미 SSE 응답을 만들어 주기 때문에 Next.js는 `EventSource`만 사용하면 됩니다.

## **2. ReadableStream의 역할**

Next.js Route Handler 코드를 다시 보겠습니다.
```ts
const stream = new ReadableStream({
    async start(controller) {

        for (let i = 1; i <= 10; i++) {

            const data = {
                progress: i * 10
            };

            controller.enqueue(
                new TextEncoder().encode(
                    `data: ${JSON.stringify(data)}\n\n`
                )
            );

            await new Promise(resolve =>
                setTimeout(resolve, 1000)
            );
        }

        controller.close();
    }
});
```


각 API의 역할은 다음과 같습니다.

|API|역할|
|---|---|
|`ReadableStream`|스트리밍 데이터 생성 객체|
|`start()`|스트림이 시작될 때 실행|
|`controller.enqueue()`|스트림에 데이터 추가|
|`TextEncoder()`|문자열을 바이트 데이터로 변환|
|`controller.close()`|스트림 종료|

즉, Python FastAPI의 `yield`와 비슷한 목적으로 데이터를 순차적으로 전달하는 것입니다.

다만 구현 방식은 다릅니다.

## **3. Python FastAPI와 Next.js 비교**

두 서버의 스트리밍 구현을 비교하면 이해하기 쉽습니다.

**FastAPI**
```python
async def event_generator():

    for i in range(10):
        yield f"data: {i}\n\n"

        await asyncio.sleep(1)
```

Async Generator가 값을 하나씩 반환

**Next.js**
```ts
const stream = new ReadableStream({
    async start(controller) {

        for (let i = 0; i < 10; i++) {

            controller.enqueue(
                encoder.encode(`data: ${i}\n\n`)
            );

            await sleep(1000);
        }

        controller.close();
    }
});
```

ReadableStream Controller가 데이터를 하나씩 추가

두 방식 모두 스트리밍 응답을 생성하지만, Python은 Generator 문법을 이용하고 Next.js는 Web Streams API를 이용합니다.

## **4. Next.js에서 FastAPI SSE를 사용한다면?**

여기가 가장 중요한 부분입니다.

현재처럼 Next.js를 프론트엔드로, FastAPI를 백엔드로 사용하는 구조라면 Next.js에서 `ReadableStream`을 직접 구현할 필요가 없습니다.

다음 코드만으로 충분합니다.

```ts
"use client";

import { useEffect } from "react";

export default function Home() {

    useEffect(() => {

        const es = new EventSource(
            "http://localhost:8000/events"
        );

        es.onmessage = (event) => {
            console.log(JSON.parse(event.data));
        };

        return () => {
            es.close();
        };

    }, []);

    return <div>SSE 테스트</div>;
}
```

추천 구조

- Next.js: `EventSource`로 SSE 수신
    
- FastAPI: `StreamingResponse`로 SSE 송신
    
- Python: `async def + yield`로 이벤트 생성
    

**결론적으로 ReadableStream은 Next.js 자체를 스트리밍 서버로 만들 때 필요한 기술입니다. FastAPI가 SSE 서버라면 Next.js에서는 HTML과 동일하게 EventSource만 사용하면 됩니다.**

참고로 Next.js의 `ReadableStream`은 SSE뿐 아니라 AI 스트리밍 응답, 대용량 파일 전송 등에도 활용할 수 있는 Web 표준 API입니다.