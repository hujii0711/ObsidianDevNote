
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


---

Next.js에서 SSE(Server-Sent Events)를 구현하는 방법은 크게 두 가지입니다.

1. **Next.js가 SSE 서버 역할을 하는 방식**: Route Handler에서 `ReadableStream`을 반환
    
2. **FastAPI가 SSE 서버 역할을 하는 방식**: Next.js의 Client Component에서 `EventSource`로 FastAPI에 직접 연결
    

앞서 FastAPI SSE를 학습했으므로 두 번째 방식도 함께 설명하겠습니다.

여기서는 **Next.js App Router + TypeScript** 기준으로 작성하겠습니다.

## **1. Next.js 자체에서 SSE 서버 구현**

Next.js App Router에서는 `app/api/.../route.ts`를 사용합니다. Route Handler는 Web 표준 `Request`, `Response` API를 지원하므로 `ReadableStream`으로 SSE를 구현할 수 있습니다.

Next.js+1

### **디렉터리 구조**

```
src/
└── app/
    ├── api/
    │   └── events/
    │       └── route.ts
    └── page.tsx
```

### **① SSE 서버 구현**

**app/api/events/route.ts**

```ts

const encoder = new TextEncoder();

function sleep(ms: number) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

export async function GET(request: Request) {

    const stream = new ReadableStream({
        async start(controller) {

            try {
                for (let i = 1; i <= 10; i++) {

                    // 클라이언트 연결 종료 확인
                    if (request.signal.aborted) {
                        break;
                    }

                    const data = {
                        progress: i * 10,
                        message: `작업 진행 중: ${i * 10}%`
                    };

                    const message =
                        `data: ${JSON.stringify(data)}\n\n`;

                    controller.enqueue(
                        encoder.encode(message)
                    );

                    await sleep(1000);
                }

                // 완료 이벤트
                if (!request.signal.aborted) {
                    controller.enqueue(
                        encoder.encode(
                            `event: complete\ndata: {"message":"작업 완료"}\n\n`
                        )
                    );

                    controller.close();
                }

            } catch (error) {
                controller.error(error);
            }
        },

        cancel() {
            console.log("SSE 클라이언트 연결 종료");
        }
    });

    return new Response(stream, {
        headers: {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    });
}
```

**핵심 API**

|API|역할|
|---|---|
|`ReadableStream`|스트리밍 데이터 생성|
|`start()`|스트림 생성 시 실행|
|`controller.enqueue()`|클라이언트에 데이터 전달|
|`controller.close()`|스트림 정상 종료|
|`controller.error()`|스트림 오류 처리|
|`cancel()`|스트림 취소 처리|

### **② Client Component 구현**

**app/page.tsx**

```ts

"use client";

import { useState } from "react";

export default function Home() {

    const [progress, setProgress] = useState(0);
    const [message, setMessage] = useState("");
    const [eventSource, setEventSource] =
        useState<EventSource | null>(null);

    const startSSE = () => {

        // 기존 연결 종료
        eventSource?.close();

        const es = new EventSource("/api/events");

        setEventSource(es);

        // 일반 메시지 수신
        es.onmessage = (event) => {

            const data = JSON.parse(event.data);

            setProgress(data.progress);
            setMessage(data.message);
        };

        // 작업 완료 이벤트
        es.addEventListener("complete", (event) => {

            const data = JSON.parse(event.data);

            setMessage(data.message);

            es.close();
            setEventSource(null);
        });

        // 오류 처리
        es.onerror = () => {
            console.log("SSE 연결 오류");
        };
    };

    const stopSSE = () => {

        eventSource?.close();

        setEventSource(null);
        setMessage("연결 종료");
    };

    return (
        <main>
            <h2>SSE 작업 진행 상황</h2>

            <progress
                value={progress}
                max={100}
            />

            <p>{progress}%</p>
            <p>{message}</p>

            <button onClick={startSSE}>
                작업 시작
            </button>

            <button onClick={stopSSE}>
                연결 종료
            </button>
        </main>
    );
}
```

### **③ 실행 및 테스트**

```
npm run dev
```

브라우저에서 접속합니다.

```
http://localhost:3000
```

작업 시작 버튼을 누르면 Next.js 서버가 1초 간격으로 진행률을 전송합니다.

## **2. Next.js에서 FastAPI SSE 서버에 직접 연결**

실제 프로젝트에서는 Next.js를 프론트엔드로 사용하고 FastAPI를 백엔드로 사용한다면 이 방식이 자연스럽습니다.

**Next.js Client Component**
`new EventSource()`
⬇️
HTTP SSE 연결

**FastAPI Backend**
`StreamingResponse()`
⬇️
**SSE Event Stream**
`data: {...}`

### **① FastAPI 서버**

앞서 작성한 FastAPI SSE 코드를 그대로 사용하면 됩니다.

```python
@app.get("/events")
async def events():
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )
```

### **② Next.js Client Component**

**app/page.tsx**

```ts

"use client";

import { useRef, useState } from "react";

export default function Home() {

    const eventSourceRef = useRef<EventSource | null>(null);

    const [progress, setProgress] = useState(0);
    const [message, setMessage] = useState("");

    const startSSE = () => {

        // 기존 연결 종료
        eventSourceRef.current?.close();

        const es = new EventSource(
            "http://localhost:8000/events"
        );

        eventSourceRef.current = es;

        // 일반 이벤트 수신
        es.onmessage = (event) => {

            const data = JSON.parse(event.data);

            setProgress(data.progress);
            setMessage(data.message);
        };

        // 완료 이벤트 수신
        es.addEventListener("complete", (event) => {

            const data = JSON.parse(event.data);

            setMessage(data.message);

            es.close();
            eventSourceRef.current = null;
        });

        // 연결 오류
        es.onerror = () => {
            console.log("SSE 연결 오류");
        };
    };

    const stopSSE = () => {

        eventSourceRef.current?.close();

        eventSourceRef.current = null;

        setMessage("연결 종료");
    };

    return (
        <main>
            <h2>FastAPI SSE</h2>

            <progress value={progress} max={100} />

            <p>{progress}%</p>
            <p>{message}</p>

            <button onClick={startSSE}>
                작업 시작
            </button>

            <button onClick={stopSSE}>
                연결 종료
            </button>
        </main>
    );
}
```

여기서는 `useRef`를 사용했습니다.

- `useRef`: EventSource 객체 보관
    
- `useState`: 화면에 표시할 진행률 및 메시지 관리
    

EventSource 객체는 화면 렌더링에 직접 영향을 주는 값이 아니므로 `useRef`로 관리하는 것이 적절합니다.

### **③ CORS 설정**

Next.js와 FastAPI의 포트가 다르면 CORS 설정이 필요합니다.

FastAPI:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["GET"],
    allow_headers=["*"],
)
```

인증이 필요하다면 기본 `EventSource`는 임의의 Authorization 헤더를 설정할 수 없다는 점도 고려해야 합니다.

## **3. 두 가지 구현 방식 비교**

|구분|Next.js SSE|FastAPI SSE|
|---|---|---|
|서버 구현|Route Handler|FastAPI Router|
|스트림 생성|`ReadableStream`|Async Generator|
|데이터 전송|`controller.enqueue()`|`yield`|
|응답 객체|`Response`|`StreamingResponse`|
|클라이언트|`EventSource`|`EventSource`|

핵심적으로 서버에서 스트림을 생성하는 방법만 다르고 브라우저에서 수신하는 방법은 동일합니다.

## **4. 어떤 방식을 사용하는 것이 좋을까?**

현재 설명한 AI 작업 실행 시스템을 예로 들면 다음과 같이 역할을 분리하는 것을 권장합니다.

|구성 요소|담당 역할|
|---|---|
|Next.js|UI 및 사용자 요청|
|FastAPI|API 및 작업 관리|
|JobRegistry|Job ID 및 작업 상태 관리|
|ThreadPoolExecutor|백그라운드 작업 실행|
|SSE|작업 진행 상황 전달|

추천하는 API 구조는 다음과 같습니다.

```
POST /api/jobs
    └── 작업 생성
        └── Job ID 반환

GET /api/jobs/{job_id}/events
    └── SSE 연결
        ├── progress
        ├── log
        ├── step
        ├── complete
        └── error

GET /api/jobs/{job_id}
    └── 현재 작업 상태 조회
```

Next.js는 작업 생성 요청을 보내고, FastAPI는 실제 작업을 실행하며, Next.js는 SSE로 작업 이벤트를 구독하는 방식입니다.

**추가로 실무에서 주의할 점**

- 컴포넌트가 언마운트될 때 `EventSource.close()`를 호출하도록 `useEffect` cleanup을 구현하는 것이 좋습니다.
    
- 연결이 끊어졌을 때 재연결 및 작업 이벤트 복구 정책이 필요합니다.
    
- 여러 서버 인스턴스를 운영한다면 Redis 등의 공유 이벤트 저장소나 메시지 브로커를 고려해야 합니다.
    
- 실제 배포 환경에서는 프록시 버퍼링과 서버의 최대 연결 유지 시간도 확인해야 합니다.
    
    Server-Sent Events+1
    

참고: [Next.js 공식 Route Handlers 문서](https://nextjs.org/docs/app/getting-started/route-handlers?utm_source=chatgpt.com).

**제 추천은 Next.js는 UI에 집중시키고, FastAPI가 SSE와 작업 실행을 담당하는 구조입니다.** 이렇게 하면 백엔드의 JobRegistry, ThreadPoolExecutor, LangGraph 등을 Next.js와 독립적으로 관리할 수 있습니다.