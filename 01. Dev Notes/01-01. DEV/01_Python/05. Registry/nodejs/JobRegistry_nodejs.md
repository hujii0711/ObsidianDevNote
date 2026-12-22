
# Node.js JobRegistry 구현 방법

Node.js에서도 Python의 `JobRegistry`와 동일한 개념을 구현할 수 있다.

Node.js에서는 JavaScript의 **Map 객체와 함수(Function)를 활용해 JobRegistry를 구현**하는 것이 가장 간단하고 일반적인 방법이다.

대규모 Express 프로젝트라면 JobRegistry를 별도 모듈로 분리하고, 작업 등록과 실행을 담당하는 구조로 설계하는 것을 추천한다.

## 1. Node.js JobRegistry의 기본 개념

각 Job을 고유한 이름으로 등록하고, 필요할 때 이름을 통해 조회하여 실행하는 구조다.

```
                JobRegistry
                     |
              Job 등록 및 관리
                     |
          ┌──────────┼──────────┐
          |          |          |
       Job A       Job B      Job C
          |          |          |
       데이터 수집  이메일 발송  보고서 생성
```

## 2. 가장 간단한 구현 방법

JavaScript의 `Map`을 활용하면 별도의 라이브러리 없이 구현할 수 있다.

### 2.1 JobRegistry 구현

`job-registry.js`
```js
class JobRegistry {
    constructor() {
        this.jobs = new Map();
    }

    // Job 등록
    register(name, handler) {
        if (this.jobs.has(name)) {
            throw new Error(`Already registered: ${name}`);
        }

        this.jobs.set(name, handler);
    }

    // Job 조회
    get(name) {
        return this.jobs.get(name);
    }

    // Job 실행
    async execute(name, ...args) {
        const job = this.get(name);

        if (!job) {
            throw new Error(`Job not found: ${name}`);
        }

        return await job(...args);
    }

    // 등록된 Job 목록
    list() {
        return [...this.jobs.keys()];
    }

    // Job 삭제
    unregister(name) {
        return this.jobs.delete(name);
    }
}

module.exports = JobRegistry;
```

### 2.2 Job 구현

`jobs/data-job.js`
```js
async function collectData() {
    console.log("데이터 수집 작업 실행");

    return {
        status: "success",
        message: "데이터 수집 완료"
    };
}

module.exports = collectData;
```

`jobs/email-job.js`
```js
async function sendEmail(email) {
    console.log(`${email} 에 이메일 발송`);

    return {
        status: "success",
        email
    };
}

module.exports = sendEmail;
```

### 2.3 Job 등록 및 실행

`main.js`
```js
const JobRegistry = require("./job-registry");

const collectData = require("./jobs/data-job");
const sendEmail = require("./jobs/email-job");

// Registry 생성
const registry = new JobRegistry();

// Job 등록
registry.register("data_collect", collectData);
registry.register("email_send", sendEmail);

// 등록된 Job 목록
console.log(registry.list());

// Job 실행
async function main() {
    await registry.execute("data_collect");

    await registry.execute(
        "email_send",
        "test@example.com"
    );
}

main();
```

**실행 결과**
```
[ 'data_collect', 'email_send' ]

데이터 수집 작업 실행

test@example.com 에 이메일 발송
```

## 3. 데코레이터 방식으로 구현하기

Python의 `@JobRegistry.register()`와 유사한 방식도 Node.js에서 구현할 수 있다.

JavaScript에서는 고차 함수(Higher-Order Function)를 활용할 수 있다.

### 3.1 JobRegistry 구현

```js
class JobRegistry {
    static jobs = new Map();

    static register(name) {
        return function (handler) {
            JobRegistry.jobs.set(name, handler);
            return handler;
        };
    }

    static async execute(name, ...args) {
        const job = JobRegistry.jobs.get(name);

        if (!job) {
            throw new Error(`Job not found: ${name}`);
        }

        return await job(...args);
    }
}
```

### 3.2 사용 방법

```js
const collectData = JobRegistry.register("data_collect")(
    async () => {
        console.log("데이터 수집 실행");
    }
);

const sendEmail = JobRegistry.register("email_send")(
    async (email) => {
        console.log(`이메일 발송: ${email}`);
    }
);

// 실행
await JobRegistry.execute("data_collect");

await JobRegistry.execute(
    "email_send",
    "test@example.com"
);
```

참고로 위 방식은 데코레이터 문법 자체가 아니라 데코레이터와 유사한 함수 등록 패턴이다. JavaScript의 실제 데코레이터 문법을 사용하려면 별도의 문법 및 런타임 지원이 필요하다.

## 4. Express 대규모 프로젝트에서의 디렉터리 구조

실제 협업 프로젝트에서는 JobRegistry를 Core 영역에 두고, Job 구현체를 별도로 관리하는 것을 추천한다.

### 4.1 디렉터리 구조

```
src/
├── app.js
│
├── core/
│   └── registry/
│       └── job-registry.js
│
├── jobs/
│   ├── index.js
│   ├── data-collection.job.js
│   ├── email-notification.job.js
│   └── report-generation.job.js
│
├── services/
│   └── job.service.js
│
├── routes/
│   └── job.routes.js
│
└── controllers/
    └── job.controller.js
```

### 4.2 디렉터리별 역할

|디렉터리|역할|
|---|---|
|core/registry|JobRegistry 구현 및 관리|
|jobs|실제 작업 로직 구현|
|services|작업 실행 및 비즈니스 처리|
|controllers|HTTP 요청 처리|
|routes|API URL 정의|

## 5. 실무형 구조 구현 예제

### 5.1 Job 구현

`jobs/data-collection.job.js`
```js
module.exports = async function collectData() {
    console.log("데이터 수집 시작");

    // 실제 데이터 수집 로직

    return {
        success: true
    };
};
```

### 5.2 Job 등록

`jobs/index.js`
```js
const registry = require("../core/registry/job-registry");

const collectData = require("./data-collection.job");
const sendEmail = require("./email-notification.job");
const generateReport = require("./report-generation.job");

// Job 일괄 등록
registry.register("data_collect", collectData);
registry.register("email_send", sendEmail);
registry.register("report_generate", generateReport);

module.exports = registry;
```

### 5.3 Job Service

`services/job.service.js`
```js
const registry = require("../jobs");

class JobService {

    async execute(name, ...args) {
        return await registry.execute(name, ...args);
    }

    getJobs() {
        return registry.list();
    }
}

module.exports = new JobService();
```

### 5.4 Job Controller

`controllers/job.controller.js`
```js
const jobService = require("../services/job.service");

exports.executeJob = async (req, res, next) => {
    try {
        const { name } = req.params;

        const result = await jobService.execute(name);

        res.json({
            success: true,
            result
        });

    } catch (error) {
        next(error);
    }
};
```

### 5.5 Job Router

`routes/job.routes.js`
```js
const express = require("express");
const router = express.Router();

const jobController = require("../controllers/job.controller");

router.post("/:name/execute", jobController.executeJob);

module.exports = router;
```

이제 다음 API로 작업을 실행할 수 있다.

```
POST /jobs/data_collect/execute
```

## 6. JobRegistry와 유사한 Node.js 라이브러리

직접 구현하는 방법 외에도 목적에 따라 다양한 라이브러리를 활용할 수 있다.

|라이브러리|주요 역할|
|---|---|
|BullMQ|Redis 기반 작업 큐 및 비동기 작업 관리|
|Agenda|MongoDB 기반 작업 스케줄링|
|node-cron|Cron 기반 주기적 작업 실행|
|Bree|Worker Threads 기반 작업 스케줄링|
|Temporal|장기 실행 워크플로 및 작업 상태 관리|

이 라이브러리들은 단순 Registry와 동일한 기능만 제공하는 것이 아니라 실행 및 스케줄링 기능까지 포함하는 경우가 많다.

## 7. JobRegistry와 작업 실행 시스템의 차이

실무에서 중요한 부분이다.

JobRegistry는 작업을 등록하고 찾아서 실행하는 관리 구조이지, 그 자체로 작업 큐나 스케줄러는 아니다.

|구분|역할|
|---|---|
|JobRegistry|작업 등록 및 조회|
|JobRunner|등록된 작업 실행|
|JobScheduler|특정 시간에 작업 실행|
|JobQueue|작업 대기열 관리|
|Worker|작업을 실제로 처리하는 실행 프로세스|

### 7.1 대규모 시스템 아키텍처 예시

```
             Express API
                  |
             JobRegistry
                  |
             JobQueue
              (BullMQ)
                  |
            Redis Queue
                  |
            Worker Process
                  |
             실제 작업 처리
```

각 구성 요소의 역할은 다음과 같다.

1. **Express API**: 클라이언트의 작업 실행 요청 수신
2. **JobRegistry**: 실행할 작업 종류와 핸들러 관리
3. **JobQueue**: 작업 대기열 및 분배
4. **Redis**: 작업 큐 데이터 저장 및 전달
5. **Worker Process**: 실제 작업 처리

이 구조에서는 Registry가 작업 종류를 관리하고, BullMQ가 작업을 큐에 넣고 관리하며, Worker가 실제 작업을 수행한다.

## 8. 최종 정리 및 추천

Node.js에서 JobRegistry를 구현하는 방법은 크게 두 가지다.

|방식|설명|
|---|---|
|Map 기반 Registry|단순하고 직관적이며 확장하기 쉬움|
|Decorator 패턴|함수 선언과 동시에 작업을 등록할 수 있어 코드가 간결함|

실무에서는 다음과 같이 선택하면 된다.

|상황|추천 방식|
|---|---|
|단순 작업 등록 및 실행|Map 기반 JobRegistry|
|플러그인 방식의 작업 확장|Decorator 패턴|
|주기적인 작업 실행|node-cron 또는 Agenda|
|비동기 작업 및 분산 처리|BullMQ|
|장기 실행 워크플로|Temporal|

### 권장 아키텍처

대규모 Express 프로젝트에서는 다음 구조를 추천한다.

- Map 기반 JobRegistry를 Core에 구현
- 실제 Job은 별도 모듈로 분리
- JobService에서 작업 실행 관리
- 작업이 많거나 실행 시간이 길면 BullMQ 도입
- Worker Process를 API 서버와 분리하여 운영

이렇게 하면 새로운 Job이 추가되더라도 Registry의 내부 구현을 변경하지 않고 등록만 추가하면 되므로 유지보수와 확장에 유리하다.

실행 가능한 전체 예제로 정리해줘CommonJS와 ES 모듈을 구분해줘