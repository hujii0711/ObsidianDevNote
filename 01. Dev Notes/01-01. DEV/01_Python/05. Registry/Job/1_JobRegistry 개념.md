
`JobRegistry`는 Python에서 실행되는 작업(Job)을 등록하고 관리하기 위한 레지스트리(Registry) 패턴입니다.
Python 표준 라이브러리에 포함된 클래스는 아니며, 사용하는 프레임워크나 라이브러리에 따라 구현과 역할이 달라질 수 있습니다.

일반적으로 백그라운드 작업이나 스케줄링 시스템에서 다음과 같은 역할을 수행합니다.
- 실행할 작업(Job) 등록
- 작업 이름 또는 ID를 기준으로 작업 관리
- 등록된 작업 조회
- 작업 실행 및 상태 관리
- 작업 중복 등록 방지
- 작업 삭제 및 실행 취소

## 1. JobRegistry의 기본 구조

일반적으로 다음과 같은 구조로 구현할 수 있습니다.

```
             JobRegistry
                   |
       작업 등록 및 관리
                   |
       ┌───────────┼───────────┐
       |           |           |
     Job A       Job B       Job C
       |           |           |
    데이터 수집  이메일 발송  파일 처리
```

각 작업을 고유한 이름으로 등록하고 필요할 때 찾아서 실행하는 구조입니다.

## 2. 간단한 JobRegistry 구현 예제

Python의 딕셔너리를 이용하면 간단한 JobRegistry를 직접 구현할 수 있습니다.

### 2.1 디렉터리 구조

```
job-example/
├── main.py
├── job_registry.py
└── jobs/
    ├── __init__.py
    ├── data_job.py
    └── email_job.py
```

### 2.2 job_registry.py

작업을 등록하고 조회 및 실행하는 역할을 담당합니다.

```python
class JobRegistry:

    def __init__(self):
        self.jobs = {}

    # Job 등록
    def register(self, name, func):
        if name in self.jobs:
            raise ValueError(f"이미 등록된 Job: {name}")

        self.jobs[name] = func

    # Job 조회
    def get(self, name):
        return self.jobs.get(name)

    # Job 실행
    def execute(self, name, *args, **kwargs):
        job = self.get(name)

        if job is None:
            raise ValueError(f"등록되지 않은 Job: {name}")

        return job(*args, **kwargs)

    # 등록된 Job 목록
    def list_jobs(self):
        return list(self.jobs.keys())
```

### 2.3 jobs/data_job.py

```python
def collect_data():
    print("데이터 수집 작업 실행")

    return {
        "status": "success",
        "message": "데이터 수집 완료"
    }
```

### 2.4 jobs/email_job.py

```python
def send_email(email):
    print(f"{email} 에 이메일 발송")

    return {
        "status": "success",
        "email": email
    }
```

### 2.5 main.py

```python
from job_registry import JobRegistry

from jobs.data_job import collect_data
from jobs.email_job import send_email


# Registry 생성
registry = JobRegistry()

# Job 등록
registry.register("data_collect", collect_data)
registry.register("email_send", send_email)


# 등록된 Job 목록
print(registry.list_jobs())

# Job 실행
registry.execute("data_collect")

registry.execute(
    "email_send",
    "test@example.com"
)
```

**실행 결과**

```
['data_collect', 'email_send']

데이터 수집 작업 실행

test@example.com 에 이메일 발송
```

## 3. 데코레이터를 활용한 JobRegistry 구현

실제 프로젝트에서는 데코레이터를 이용해 작업을 등록하는 방식도 활용할 수 있습니다.

### 3.1 JobRegistry 구현

```python
class JobRegistry:

    jobs = {}

    @classmethod
    def register(cls, name):
        def decorator(func):
            cls.jobs[name] = func
            return func

        return decorator

    @classmethod
    def execute(cls, name, *args, **kwargs):
        job = cls.jobs.get(name)

        if job is None:
            raise ValueError(f"Job not found: {name}")

        return job(*args, **kwargs)
```

### 3.2 사용 방법

```python
@JobRegistry.register("data_collect")
def collect_data():
    print("데이터 수집 실행")


@JobRegistry.register("email_send")
def send_email(email):
    print(f"이메일 발송: {email}")


# 실행
JobRegistry.execute("data_collect")

JobRegistry.execute(
    "email_send",
    "test@example.com"
)
```

이 방식의 장점은 별도의 `register()` 호출 없이 함수 선언만으로 작업을 등록할 수 있다는 것입니다.

## 4. Python 프로젝트에서의 활용 라이브러리

JobRegistry와 유사한 작업 관리 기능은 여러 라이브러리에서 제공됩니다.

|라이브러리|주요 역할|
|---|---|
|APScheduler|특정 시간이나 주기로 작업 실행|
|Celery|분산 비동기 작업 처리|
|RQ|Redis 기반 백그라운드 작업 처리|
|Dramatiq|메시지 브로커 기반 비동기 작업|
|FastAPI BackgroundTasks|HTTP 요청 이후 간단한 백그라운드 작업|

각 기술의 역할을 구분하면 다음과 같습니다.

- **JobRegistry**: 실행할 작업을 등록하고 관리
- **APScheduler**: 작업의 실행 시점과 주기 관리
- **Celery**: 작업을 별도 프로세스나 서버에서 비동기적으로 실행

즉, JobRegistry 자체가 반드시 스케줄러나 비동기 실행 엔진을 의미하는 것은 아닙니다.

## 5. 대규모 FastAPI 프로젝트에서의 활용

대규모 FastAPI 프로젝트라면 다음과 같은 구조로 확장할 수 있습니다.

### 5.1 디렉터리 구조

```
app/
├── main.py
│
├── core/
│   └── job_registry.py
│
├── jobs/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── report_generation.py
│   └── email_notification.py
│
├── services/
│   └── job_service.py
│
└── api/
    └── job_router.py
```

### 5.2 구성 요소별 역할

|구성 요소|역할|
|---|---|
|JobRegistry|작업 등록 및 관리|
|Jobs|실제 작업 로직|
|JobService|작업 실행 및 비즈니스 처리|
|JobRouter|API를 통한 작업 요청|

이렇게 분리하면 작업이 100개 이상으로 증가하더라도 작업 등록과 실행을 일관되게 관리할 수 있습니다.

## 6. 핵심 정리

JobRegistry는 작업을 중앙에서 등록하고 관리하는 패턴입니다.

Python에서는 딕셔너리와 데코레이터를 활용해 직접 구현할 수 있으며, 실제 운영 환경에서는 APScheduler나 Celery 같은 실행 시스템과 함께 구성할 수 있습니다.

| 구분  | 설명                     |
| --- | ---------------------- |
| 등록  | 작업 이름과 실행 함수를 연결       |
| 조회  | 작업 이름으로 실행 함수 검색       |
| 실행  | 등록된 작업 호출              |
| 관리  | 작업 중복 등록 방지 및 목록 관리    |
| 확장  | 스케줄링, 비동기 실행, 분산 처리 연동 |

**주의:** `JobRegistry`는 Python 표준 클래스가 아닙니다. 특정 라이브러리에서 제공하는 `JobRegistry`를 의미한다면 해당 라이브러리에 따라 API와 구현 방식이 달라질 수 있습니다.