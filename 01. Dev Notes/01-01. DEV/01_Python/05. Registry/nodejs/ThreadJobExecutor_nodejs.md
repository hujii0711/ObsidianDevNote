
# Python ThreadJobExecutor의 Node.js 대체 방법

Python의 `ThreadJobExecutor`와 동일한 역할을 Node.js에서 구현하려면 **Worker Threads 또는 Thread Pool 기반 실행 구조**를 사용하면 됩니다.

Node.js는 기본적으로 이벤트 루프 기반의 비동기 I/O 처리가 강점이므로, 작업의 성격에 따라 적절한 기술을 선택해야 합니다.

## 1. Python과 Node.js 대응 관계

|Python|Node.js|주요 역할|
|---|---|---|
|ThreadJobExecutor|Worker Threads|별도 스레드에서 작업 실행|
|asyncio.to_thread()|Worker Thread Pool|동기 작업을 별도 스레드에서 실행|
|ProcessPoolExecutor|Child Process / Worker Threads|CPU 집약적인 작업 분리|
|asyncio.gather()|Promise.all()|여러 비동기 작업 동시 실행|
|APScheduler|node-cron / BullMQ|작업 스케줄링|

주요 차이점은 다음과 같습니다.
- Python의 `asyncio.to_thread()`는 기존 스레드 풀을 활용합니다.
- Node.js의 `worker_threads`는 별도 JavaScript 실행 환경을 가진 스레드를 생성합니다.
- Node.js의 일반적인 비동기 I/O는 별도 Worker Thread 없이도 이벤트 루프를 블로킹하지 않습니다.

따라서 Python의 ThreadJobExecutor를 대체할 때는 작업 종류부터 구분해야 합니다.

## 2. Node.js에서 사용할 수 있는 기술

### 2.1 Worker Threads
JavaScript 코드를 별도의 스레드에서 실행합니다.

- CPU 집약적인 작업
- 동기 블로킹 작업
- 이벤트 루프와 독립적인 연산

### 2.2 libuv Thread Pool
Node.js 내부에서 파일 시스템, 일부 암호화 및 압축 작업 등을 처리할 때 사용하는 스레드 풀입니다.
애플리케이션에서 직접 스레드를 관리하는 용도와는 구분해야 합니다.

### 2.3 BullMQ

Redis 기반 작업 큐입니다.
- 백그라운드 작업 처리
- 작업 재시도
- 작업 상태 관리
- 여러 Worker 프로세스에서 작업 분산
- 예약 및 반복 작업

여러 서버에서 작업을 분산해야 하는 시스템에 적합합니다.

## 3. Worker Threads로 ThreadJobExecutor 구현

Python의 ThreadJobExecutor와 가장 직접적으로 대응하는 방식입니다.

### 3.1 디렉터리 구조

```
node-job-executor/
├── main.js
├── thread-job-executor.js
└── workers/
    ├── data-worker.js
    └── report-worker.js
```

### 3.2 ThreadJobExecutor 구현

`thread-job-executor.js`

```js
const { Worker } = require("worker_threads");
const path = require("path");

class ThreadJobExecutor {

    constructor() {
        this.workers = new Set();
    }

    execute(workerFile, data) {

        return new Promise((resolve, reject) => {

            const worker = new Worker(
                path.resolve(workerFile),
                {
                    workerData: data
                }
            );

            this.workers.add(worker);

            worker.on("message", (result) => {
                resolve(result);
            });

            worker.on("error", (error) => {
                reject(error);
            });

            worker.on("exit", (code) => {
                this.workers.delete(worker);

                if (code !== 0) {
                    reject(
                        new Error(`Worker stopped: ${code}`)
                    );
                }
            });

        });
    }
}

module.exports = ThreadJobExecutor;
```

이 클래스는 Worker Thread를 생성하고 작업 결과를 Promise로 반환합니다.

### 3.3 Worker 작업 구현

`workers/data-worker.js`
```js
const {
    parentPort,
    workerData
} = require("worker_threads");

function collectData(data) {

    console.log("데이터 수집 시작:", data);

    // 실제 작업 로직

    return {
        status: "success",
        result: `${data.name} 작업 완료`
    };
}

const result = collectData(workerData);

parentPort.postMessage(result);
```

`workers/report-worker.js`
```js
const {
    parentPort,
    workerData
} = require("worker_threads");

function generateReport(data) {

    return {
        status: "success",
        reportName: data.name,
        message: "보고서 생성 완료"
    };
}

const result = generateReport(workerData);

parentPort.postMessage(result);
```

Worker Thread에서는 `workerData`를 통해 전달받은 데이터를 사용할 수 있습니다.

### 3.4 실행

`main.js`
```js
const ThreadJobExecutor =
    require("./thread-job-executor");

const executor = new ThreadJobExecutor();

async function main() {

    const results = await Promise.all([

        executor.execute(
            "./workers/data-worker.js",
            { name: "Data Job" }
        ),

        executor.execute(
            "./workers/report-worker.js",
            { name: "Report Job" }
        )

    ]);

    console.log(results);
}

main();
```

실행 결과 예시:

```
데이터 수집 시작: { name: 'Data Job' }

[
  {
    status: 'success',
    result: 'Data Job 작업 완료'
  },
  {
    status: 'success',
    reportName: 'Report Job',
    message: '보고서 생성 완료'
  }
]
```

> 위 예제는 작업마다 새로운 Worker를 생성합니다. 실제 운영 환경에서는 작업마다 스레드를 생성하는 것보다 Thread Pool을 사용하는 것이 효율적입니다.

## 4. 실무형 ThreadJobExecutor: Worker Pool

대규모 프로젝트에서는 Worker Thread를 매번 생성하지 않고 미리 일정 개수의 Worker를 생성해 재사용하는 구조가 좋습니다.

### 4.1 Worker Pool 구조

```
                  ThreadJobExecutor
                         |
                         v
                     Worker Pool
                         |
             ┌───────────┼───────────┐
             |           |           |
          Worker 1    Worker 2    Worker 3
             |           |           |
          작업 실행    작업 실행    작업 실행
             |           |           |
             └───────────┼───────────┘
                         |
                         v
                   Promise 결과 반환
```

직접 Worker Pool을 구현할 수도 있지만, 실무에서는 검증된 라이브러리를 활용하는 편이 좋습니다.

대표적으로 `Piscina`가 있습니다.

### 4.2 Piscina 설치

```
npm install piscina
```

### 4.3 Worker 구현

`workers/data-worker.js`
```js
module.exports = async function (data) {

    console.log("작업 실행:", data.name);

    // CPU 집약적인 작업 또는 동기 작업

    return {
        status: "success",
        message: `${data.name} 완료`
    };
};
```

### 4.4 ThreadJobExecutor 구현

`thread-job-executor.js`
```js
const Piscina = require("piscina");
const path = require("path");

class ThreadJobExecutor {

    constructor(options = {}) {

        this.pool = new Piscina({
            filename: path.resolve(
                __dirname,
                "workers/data-worker.js"
            ),

            minThreads: options.minThreads ?? 2,
            maxThreads: options.maxThreads ?? 5
        });
    }

    async execute(data) {
        return await this.pool.run(data);
    }

    async close() {
        await this.pool.destroy();
    }
}

module.exports = ThreadJobExecutor;
```

### 4.5 실행

`main.js`
```js
const ThreadJobExecutor =
    require("./thread-job-executor");

const executor = new ThreadJobExecutor({
    minThreads: 2,
    maxThreads: 5
});

async function main() {

    try {

        const results = await Promise.all([
            executor.execute({ name: "Job A" }),
            executor.execute({ name: "Job B" }),
            executor.execute({ name: "Job C" })
        ]);

        console.log(results);

    } finally {
        await executor.close();
    }
}

main();
```

Piscina는 Worker Thread Pool을 관리하며 다음 기능을 제공합니다.
- Worker Thread 재사용
- 동시 작업 실행
- 최대 스레드 수 제한
- Promise 기반 결과 반환
- 작업 오류 전달
- Worker 종료 및 자원 정리

공식 문서: [https://github.com/piscinajs/piscina](https://github.com/piscinajs/piscina)

## 5. Node.js의 작업 종류별 실행 방식

모든 작업에 Worker Thread를 사용하는 것은 오히려 비효율적일 수 있습니다.

|작업 유형|추천 기술|이유|
|---|---|---|
|외부 REST API 호출|fetch + async/await|비동기 I/O 지원|
|DB 조회|DB Driver + async/await|비동기 I/O 지원|
|파일 읽기|fs.promises|비동기 I/O 지원|
|CPU 집약적 연산|Worker Threads / Piscina|별도 스레드에서 실행|
|동기 블로킹 함수|Worker Threads / Piscina|이벤트 루프 보호|
|대규모 백그라운드 작업|BullMQ|작업 큐 및 분산 처리|
|주기적인 작업|node-cron / BullMQ|스케줄링|

특히 Node.js의 `fs.promises`, `fetch`, 비동기 DB 드라이버 등을 사용하는 작업은 별도의 Worker Thread로 옮길 필요가 없는 경우가 많습니다.

## 6. JobRegistry와 ThreadJobExecutor 결합

앞서 설명한 JobRegistry와 ThreadJobExecutor를 결합하면 다음과 같은 구조를 만들 수 있습니다.

```
                  JobRegistry
                       |
                 작업 등록 및 조회
                       |
                       v
                  JobExecutor
                       |
              ┌────────┴────────┐
              |                 |
        AsyncJobExecutor   ThreadJobExecutor
              |                 |
          비동기 I/O          Worker Pool
              |                 |
          API / DB         Worker Threads
```

각 구성 요소의 역할은 다음과 같습니다.

|구성 요소|역할|
|---|---|
|JobRegistry|실행 가능한 작업 등록 및 조회|
|AsyncJobExecutor|비동기 I/O 작업 실행|
|ThreadJobExecutor|Worker Thread 기반 작업 실행|
|Worker Pool|스레드 생성 및 재사용 관리|
|JobService|작업 실행 및 비즈니스 로직 관리|

이렇게 설계하면 작업의 종류에 따라 실행 방식을 선택할 수 있습니다.

## 7. 최종 추천

대규모 Express 프로젝트를 기준으로 다음과 같이 추천합니다.

|요구사항|추천 기술|
|---|---|
|일반적인 API 및 DB 작업|async/await|
|동기 블로킹 작업 실행|Piscina|
|CPU 집약적인 연산|Piscina|
|여러 서버에서 작업 분산|BullMQ|
|주기적인 배치 작업|BullMQ 또는 node-cron|

### 결론

Python의 `ThreadJobExecutor`를 Node.js로 대체하려면 **Piscina를 가장 먼저 검토하는 것을 추천합니다.**

Worker Thread를 직접 관리하는 복잡성을 줄이면서 다음 기능을 구현할 수 있기 때문입니다.

- 스레드 풀 관리
- 동시 실행 제한
- 작업 분배
- Promise 기반 비동기 실행
- 오류 처리 및 자원 정리

단, Python APScheduler의 `ThreadJobExecutor`와 완전히 동일한 클래스가 아니라 실행 모델을 대응시키는 대체 기술이라는 점은 구분해야 합니다.

### 권장 아키텍처

앞서 구현한 `JobRegistry`와 이번 `ThreadJobExecutor`를 결합한다면 다음과 같이 설계하는 것이 좋습니다.

```
src/
├── core/
│   ├── registry/
│   │   └── job-registry.js
│   │
│   └── executor/
│       ├── async-job-executor.js
│       └── thread-job-executor.js
│
├── jobs/
│   ├── index.js
│   ├── data-collection.job.js
│   └── report-generation.job.js
│
├── workers/
│   ├── data-worker.js
│   └── report-worker.js
│
├── services/
│   └── job.service.js
│
└── app.js
```

설계 원칙은 다음과 같습니다.
1. `JobRegistry`에는 작업 이름과 실행 핸들러를 등록합니다.
2. `AsyncJobExecutor`는 일반적인 비동기 I/O 작업을 처리합니다.
3. `ThreadJobExecutor`는 Piscina를 이용해 CPU 집약적인 작업을 처리합니다.
4. `JobService`는 작업 등록과 실행을 조율합니다.
5. 작업의 재시도, 분산 실행, 스케줄링이 필요해지면 BullMQ를 추가합니다.

이처럼 **작업 등록(JobRegistry)과 작업 실행(JobExecutor)을 분리**하면 대규모 프로젝트에서도 실행 방식의 변경이나 확장이 쉬워집니다.