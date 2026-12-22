
FastAPI에서 **DDD(Domain-Driven Design, 도메인 주도 설계) 4계층 구조**를 업무 모듈(Bounded Context / 도메인 모듈, 예: `order`, `billing`, `user`) 단위로 구성하면, 웹 프레임워크(FastAPI)와 데이터베이스(SQLAlchemy 등)의 변경으로부터 핵심 비즈니스 규칙을 보호할 수 있습니다.

### 업무 모듈 기준 디렉터리 구조 예시
일반적인 계층형(`routers/`, `services/`, `models/`) 구조 대신 **업무 도메인(`modules/<도메인>/`)** 아래에 4계층을 배치하면, 관련 코드가 한곳에 모여 응집도가 높아집니다.


```
app/
├── main.py
├── core/                      # 설정, DB 세션, 공통 예외, 보안
└── modules/
    └── order/                 # 예: '주문' 업무 모듈
        ├── presentation/      # 1. Presentation 계층
        │   ├── router.py      # FastAPI APIRouter 엔드포인트
        │   └── schemas.py     # 요청/응답 Pydantic 스키마
        ├── application/       # 2. Application 계층
        │   ├── use_cases.py   # 유스케이스(명령/조회 흐름 조율)
        │   ├── commands.py    # 입력 DTO
        │   └── queries.py     # 조회용 DTO / 읽기 모델
        ├── domain/            # 3. Domain 계층
        │   ├── entities.py    # 엔티티, 애그리거트 루트
        │   ├── value_objects.py # 값 객체(Money, OrderStatus 등)
        │   ├── repositories.py # 저장소 인터페이스(ABC / Protocol)
        │   ├── services.py    # 도메인 서비스
        │   └── exceptions.py  # 도메인 규칙 위반 예외
        └── infrastructure/    # 4. Infrastructure 계층
            ├── models.py      # ORM 모델(SQLAlchemy 등)
            ├── repositories.py # 저장소 구현체
            └── gateways.py    # 외부 PG/메시지 큐 연동 어댑터
```

### 4계층별 역할과 FastAPI 매핑

| **계층**             | **핵심 역할**                                    | **FastAPI 모듈 내 주요 구성 요소**                                           | **의존 방향 규칙**                           |
| ------------------ | -------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------- |
| **Presentation**   | 외부 요청 수신 및 응답 직렬화, HTTP 상태 코드·인증 의존성 처리      | `APIRouter`, Pydantic 요청/응답 스키마, `Depends`                          | `application` 계층 호출(필요 시 읽기 전용 조회)     |
| **Application**    | 유스케이스 실행 순서 조율, 트랜잭션 경계 관리, 도메인 객체와 인프라 조합   | UseCase/Service 클래스, Command/Query 객체, 도메인 이벤트 발행 조율                | `domain` 및 `infrastructure` 추상화/어댑터 참조 |
| **Domain**         | 핵심 비즈니스 규칙, 상태 전이, 불변식(Invariant) 보호         | Entity, Aggregate, Value Object, Repository 인터페이스, Domain Exception | **외부 계층 의존 금지** (순수 Python 지향)         |
| **Infrastructure** | DB 영속화, 외부 API/메시지 브로커 연동, 프레임워크·라이브러리 세부 구현 | ORM 모델, Repository 구현체, 외부 클라이언트                                    | `domain` 인터페이스(저장소·도메인 모델) 구현/변환       |

### 계층별 설계 포인트와 주의점

- **Presentation 계층:** 비즈니스 규칙을 직접 넣지 않습니다. Pydantic 스키마로 입력 형식을 검증하고, FastAPI `Depends`로 인증 사용자나 유스케이스 인스턴스를 주입받은 뒤 `application` 계층에 위임합니다.

- **Application 계층:** "주문을 생성한다" 같은 한 건의 업무 흐름을 담당합니다. 도메인 엔티티를 불러와 메서드를 호출하고, 저장소를 통해 저장하며, 트랜잭션 커밋/롤백 단위를 관리합니다.

- **Domain 계층:** FastAPI `HTTPException`, Pydantic, SQLAlchemy 같은 기술 요소와 분리하는 것이 핵심입니다. 예를 들어 "결제 완료 상태의 주문은 취소할 수 없다" 같은 규칙은 `Order.cancel()` 메서드와 도메인 예외로 표현합니다.

- **Infrastructure 계층:** ORM 모델(`models.py`)과 도메인 엔티티(`entities.py`)를 분리하면 스키마 변경이나 쿼리 튜닝이 도메인 모델에 미치는 영향을 줄일 수 있습니다. Repository 구현체에서 둘 사이의 변환(Mapper)을 담당합니다.

### 업무 모듈 간 협업 방식
업무 모듈이 여럿일 때(`order` 모듈이 `inventory`나 `payment`와 연관될 때) 다른 모듈의 내부 ORM 모델이나 `domain` 엔티티를 직접 끌어다 쓰면 결합도가 높아집니다.

- **동기 호출:** 대상 모듈의 **Application 계층 유스케이스** 또는 명시적인 공개 인터페이스/포트만 호출합니다.

- **비동기·이벤트 기반:** 주문 생성 같은 사건이 발생했을 때 도메인/애플리케이션 이벤트를 발행하고, 다른 모듈이 이를 구독해 후속 처리를 수행하도록 분리하면 모듈 간 결합을 낮출 수 있습니다.

---

FastAPI에서 DDD(Domain-Driven Design, 도메인 주도 설계)의 4계층 구조를 적용하면 라우터, 비즈니스 규칙, 데이터베이스 접근이 한 곳에 섞이는 것을 막고 업무 모듈 단위로 유지보수성을 높일 수 있습니다.

## 계층별 역할과 업무 모듈 구성

일반적인 의존성 방향은 **Presentation → Application → Domain**이며, **Infrastructure**는 Domain이 정의한 인터페이스(포트/리포지토리 추상화)를 구현하거나 외부 기술 세부 사항을 캡슐화합니다.

  ![[스크린샷 2026-12-06 오전 2.26.24.png]]

|**계층**|**핵심 역할**|**주요 구성 요소(업무 모듈 내)**|**FastAPI 매핑 요소**|
|---|---|---|---|
|**Presentation**|외부 요청 수신 및 응답 직렬화|라우터, 요청/응답 스키마, 예외 핸들러|`APIRouter`, Pydantic 모델, `Depends`, HTTP 예외|
|**Application**|유스케이스 흐름 조율, 트랜잭션 경계 관리|커맨드/쿼리 핸들러, 애플리케이션 서비스, DTO|서비스 오케스트레이션, DB 세션/트랜잭션 단위 제어|
|**Domain**|핵심 비즈니스 규칙, 상태 전이, 불변식 보호|엔티티, 애그리거트, 값 객체, 도메인 서비스, 리포지토리 인터페이스, 도메인 이벤트|순수 Python 클래스/데이터클래스/ABC (프레임워크·ORM 독립)|
|**Infrastructure**|기술적 구현체 및 외부 시스템 연동|ORM 모델, 리포지토리 구현체, 외부 API 클라이언트, 메시징·캐시 어댑터|SQLAlchemy/Tortoise 모델, HTTP 클라이언트, 큐·스토리지 연동|

## 업무 모듈(Bounded Context / Feature) 폴더 구조 예시

수평 계층(`routers/`, `models/`, `services/`) 대신 업무 모듈(`orders/`, `users/`, `payments/`)을 최상위에 두고 각 모듈 내부에 4계층을 배치하면 업무 경계가 명확해집니다.

Plaintext

```
app/
├── main.py
├── core/                  # 전역 설정, 공통 예외 매핑, 보안·DB 연결 팩토리
└── modules/
    └── orders/            # '주문' 업무 모듈
        ├── presentation/
        │   ├── router.py  # FastAPI 엔드포인트, HTTP 상태 코드 및 스키마 바인딩
        │   └── schemas.py # API 입출력 Pydantic 스키마
        ├── application/
        │   ├── commands.py # 생성·취소·결제요청 등 유스케이스 및 DTO
        │   └── queries.py  # 조회 유스케이스
        ├── domain/
        │   ├── entities.py # Order, OrderItem 등 애그리거트 및 도메인 규칙
        │   ├── value_objects.py # Money, OrderStatus 등 불변 값 객체
        │   ├── repositories.py # OrderRepository 추상 인터페이스
        │   └── exceptions.py # 도메인 규칙 위반 예외
        └── infrastructure/
            ├── models.py     # ORM 테이블 매핑 모델
            ├── repositories.py # OrderRepository 구현체 및 도메인-ORM 변환
            └── clients.py    # 결제·재고 등 외부 시스템 어댑터
```

## 실무 설계 시 핵심 원칙

- **Domain 계층의 순수성 유지:** `domain/` 내부에는 FastAPI 객체(`Request`, `HTTPException`)나 ORM 세션을 직접 import하지 않는 것이 좋습니다. 비즈니스 규칙을 단위 테스트로 빠르게 검증할 수 있습니다.
    
- **스키마와 엔티티 분리:** `presentation/schemas.py`는 HTTP 계약용 Pydantic 모델로 두고, `domain/` 모델과 명시적으로 변환해야 외부 API 변경이 도메인 모델을 흔들지 않습니다.
    
- **트랜잭션은 Application 계층에서 제어:** 단일 엔티티 수정이나 여러 리포지토리·외부 호출이 엮이는 유스케이스의 커밋·롤백 경계는 `application/`에서 관리합니다.
    
- **모듈 간 직접 참조 최소화:** 다른 업무 모듈(`payments`, `inventory`)과 협업할 때는 내부 ORM 모델이나 세부 구현을 직접 끌어오기보다 애플리케이션 서비스 인터페이스나 도메인 이벤트를 통해 결합도를 낮추는 편이 안전합니다.