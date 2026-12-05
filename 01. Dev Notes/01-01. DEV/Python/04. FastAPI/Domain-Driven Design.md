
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