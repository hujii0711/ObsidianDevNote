아래는 소프트웨어 개발에서 사용하는 **Registry의 개념, 동작 방식, 활용 사례 및 Factory·DI Container와의 차이**를 Markdown 문서로 정리한 내용입니다.

# 소프트웨어에서 Registry란?

소프트웨어 개발에서 **Registry(레지스트리)**란 특정 객체, 기능, 서비스, 컴포넌트 등을 등록해 두고 중앙에서 조회하거나 관리할 수 있도록 만든 저장소 또는 관리 구조를 의미한다.

쉽게 말하면, 여러 곳에 흩어져 있는 대상을 한곳에 등록해 두고 필요할 때 이름이나 키(Key)를 통해 찾아 사용하는 방식이다.

## 1. Registry의 기본 개념

예를 들어 애플리케이션에서 여러 작업(Job)을 실행해야 한다고 가정해 보자.

### Registry가 없는 경우

작업 유형에 따라 직접 함수를 호출하는 방식이다.

```python
if job_type == "email":
    send_email()

elif job_type == "report":
    generate_report()

elif job_type == "data":
    collect_data()
```

작업이 많아지면 조건문이 계속 증가하고, 새로운 작업을 추가할 때마다 기존 코드를 수정해야 한다.

### Registry를 사용하는 경우

Registry를 사용하면 작업 이름과 실제 실행 함수를 매핑할 수 있다.

```python
job_registry = {
    "email": send_email,
    "report": generate_report,
    "data": collect_data
}

# Registry에서 작업 조회 후 실행
job = job_registry["email"]
job()
```

이처럼 Registry는 **이름과 실제 실행 대상을 연결하는 중앙 관리소** 역할을 한다.

## 2. Registry의 일반적인 동작 방식

Registry는 일반적으로 다음과 같은 과정을 거친다.

```
1. Register (등록)
       |
       v
2. Registry (저장 및 관리)
       |
       v
3. Lookup (조회)
       |
       v
4. Execute / Use (사용)
```

| 단계            | 설명                          |
| ------------- | --------------------------- |
| Register      | 객체, 함수, 서비스 등을 등록           |
| Registry      | 이름(Key)과 대상(Value)을 매핑하여 관리 |
| Lookup        | 이름이나 ID를 통해 대상 검색           |
| Execute / Use | 조회한 객체나 기능 실행 또는 사용         |

## 3. 소프트웨어에서 Registry가 사용되는 사례

Registry는 특정 기술에 국한되지 않고 다양한 소프트웨어 영역에서 사용된다.

|종류|의미|예시|
|---|---|---|
|Job Registry|실행할 작업 등록 및 관리|작업 함수 등록|
|Service Registry|서비스 위치 및 정보 관리|마이크로서비스 검색|
|Plugin Registry|플러그인 등록 및 관리|VS Code Extension|
|Component Registry|UI 컴포넌트 등록 및 관리|React 컴포넌트|
|Event Registry|이벤트 핸들러 등록 및 관리|이벤트 처리|
|Model Registry|AI 모델 버전 및 정보 관리|MLflow|
|Container Registry|컨테이너 이미지 저장 및 관리|Docker Hub|
|Route Registry|URL과 처리 함수 연결|FastAPI Router|

## 4. Registry와 Factory의 차이

Registry와 함께 자주 등장하는 개념이 Factory다.

두 개념은 비슷해 보이지만 역할이 다르다.

| 구분    | Registry        | Factory      |
| ----- | --------------- | ------------ |
| 핵심 역할 | 객체나 기능을 등록하고 관리 | 객체 생성        |
| 주요 기능 | 등록, 조회, 검색      | 인스턴스 생성      |
| 관심사   | 무엇이 등록되어 있는가?   | 어떻게 생성할 것인가? |

### 구현 예제

```python
class Registry:
    def __init__(self):
        self.items = {}

    def register(self, name, cls):
        self.items[name] = cls

    def get(self, name):
        return self.items[name]


class Factory:
    def __init__(self, registry):
        self.registry = registry

    def create(self, name):
        cls = self.registry.get(name)
        return cls()
```

### 사용 방법

```python
class EmailService:
    pass


class ReportService:
    pass


registry = Registry()

# 객체 타입 등록
registry.register("email", EmailService)
registry.register("report", ReportService)

# Factory 생성
factory = Factory(registry)

# 등록된 클래스를 이용해 인스턴스 생성
email_service = factory.create("email")
report_service = factory.create("report")
```

여기서 Registry는 클래스를 보관하고, Factory는 Registry에서 클래스를 조회해 인스턴스를 생성한다.

즉, 두 개념은 다음과 같이 협력할 수 있다.

```
          Registry
              |
        클래스 등록 및 조회
              |
              v
           Factory
              |
        객체 인스턴스 생성
              |
              v
       Service Instance
```

## 5. Registry와 DI Container의 차이

대규모 프로젝트에서는 Registry와 DI Container(의존성 주입 컨테이너)도 함께 등장한다.

|구분|Registry|DI Container|
|---|---|---|
|목적|대상 등록 및 조회|의존성 관리 및 주입|
|객체 생성|반드시 담당하지 않음|일반적으로 담당|
|의존성 해결|기본적으로 제공하지 않음|의존성 관계 해결|
|생명주기 관리|구현에 따라 다름|Singleton, Transient 등 지원 가능|

### DI Container란?

DI Container는 객체 생성과 의존성 주입을 중앙에서 관리하는 구조다.

예를 들어 FastAPI에서는 다음과 같이 `Depends()`를 이용해 의존성을 주입할 수 있다.

```python
from fastapi import FastAPI, Depends

app = FastAPI()


class UserService:
    def get_user(self):
        return {"name": "Kim"}


def get_user_service():
    return UserService()


@app.get("/users")
def get_users(
    service: UserService = Depends(get_user_service)
):
    return service.get_user()
```

여기서 `Depends()`는 의존성을 선언하고 해결하는 FastAPI의 기능이다. 일반적인 DI Container처럼 모든 객체의 등록 및 생명주기를 관리하는 별도 컨테이너와는 구분할 필요가 있다.

## 6. 핵심 개념 정리

|개념|설명|
|---|---|
|Registry|등록된 대상을 관리하는 저장소 또는 관리 구조|
|Register|대상을 등록하는 행위|
|Lookup|등록된 대상을 검색하는 행위|
|Factory|객체를 생성하는 역할|
|DI Container|객체 생성과 의존성 주입을 관리하는 역할|

### 핵심 정리

소프트웨어에서 Registry의 핵심 목적은 다음과 같다.

1. 중앙 집중식 등록 및 조회
2. 코드 간 결합도 감소
3. 새로운 기능 추가 및 확장 용이
4. 객체와 기능의 관리 편의성 향상
5. 동적으로 대상 검색 및 실행 가능

결국 Registry는 **중앙 집중식 등록 및 조회를 통해 코드의 확장성과 관리 편의성을 높이는 설계 패턴 또는 관리 구조**라고 이해하면 된다.

Registry의 장단점 추가해줘Registry 구현 예제를 더 실전적으로 바꿔줘