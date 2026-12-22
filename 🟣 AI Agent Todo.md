
## 우선 조치 사항
- [ ] 로그인한 사용자 정보 --> 이후 redux toolkit 전역 상태 관리 --> LangGraph 런타임 정보로 사용
- [ ] 대화 이력 사용자별로 thread_id별 저장 --> 대화 이력 저장 할게 없음

---
## DB화 (sqlalchemy)
- [ ] 대화 이력 사용자별로 thread_id별 저장 

---
## 개선
- [ ] 도구, LLM 등 호출시 shadcn-ui의 Trace 컴포넌트로 변경
- [ ] 불필요한 버튼 제거


---
## 고도화

#### 1. LangGraph
- [ ] 이미지 편집에서 이미지 바꾸기(LLM 재수정, pixabay)
- [ ] 웹검색으로 토대로 LLM의 답변 보강 V
- [ ] Bash를 도구로 사용하는 에이전트 V
- [ ] 장기메모리(store)에 저장해야할 사항과 checkpointer(새대화)에 저장해야할 사항 V
- [ ] 현재 페이지 코드를 기반으로 코드작성 및 수정
- [ ] 모델이 모르는 문제 웹검색으로 답변받는 그래프 V

#### 2. Next.js
- [ ] Mock 임시 데이터 제거
- [ ] 각 step시 다른 step 비활성화 V
- [ ] 완료 영상 목록 따로 메뉴로 V
- [ ] 쇼츠 생성 중 작업 진행율 보여주기 V
- [ ] 모델 토큰 사용량 통계 페이지 V
- [ ] 유저가 토큰 사용량 확인하는 페이지 V
- [ ] 스트리밍중 토큰 사용량 확인 V
- [ ] 이벤트 스트리밍: astream_events, 도구 진행 상황 표시 V
- [ ] 프로젝트 목록 셀 클릭시 쇼츠 제작이 끝난 작업은 별도 작업 결과 요약 하는 화면 V

#### 3. LLM
- [ ] LLM 메모리 절약 위한 설정 소스내 확인

#### 4. Agent
- [ ] 시스템 프롬프트와 프롬프트 모듈화(YAML) V
- [ ] 이미지 모델도 언어모델처럼 서버로 초기화
- [ ] ReAct 에이전트(답이 나올때까지 반복하는 에이전트 패턴) 실험 V
- [ ] 사용자 질의(쿼리) 재작성하는 기능 실험(프롬프트로 재작성)
- [ ] PEPL 도구화 하여 데모 만들기 V
- [ ] 파일 읽기 도구, 이메일 전송 도구, 웹 검색 도구, 데이터베이스 도구 V

#### 5. 기타
- [ ] 자막 대응하면 이미지 연결
- [ ] 자막 수정
- [ ] 테디노트 GoogleNews
- [ ] LangGraph를 SDK 버전, SDK마저 없는 버전으로 구현해보기
- [ ] Youtube Data API 활용
- [ ] JEV 도입 시도
- [ ] LangSmith 사용해보기 V
- [ ] 공공 서비스 MCP 탐색
- [ ] A2A에 대해서
- [ ] 프롬프트 캐싱, 이미 계산한 결과 저장하여 같은 요청 즉시 답변, 도구 호출 결과 캐시
- [ ] 모델 라우팅(난이도에 따른 모델 선택)
- [ ] Langfuse(오픈 소스 모니터링)
- [ ] 여러 요청을 한꺼번에 처리하는 배치 처리

---
## 추후
- [ ] 테디노트 유틸성 메서드 별도 정리
- [ ] aws로 서비스화
- [ ] 테디노트 밋업 PDF 자료
- [ ] 프롬프트로 LLM 답변 실험(prompt hub)

---
## 파이썬 문법
- [ ] GraphError 역할외 파이썬 예외클래스 정의하여 사용하는 방법
- [ ] 파이썬 예외 처리

---

## 공부

### 공통
스트리밍
LangSmith

### RAG
Naive RAG
Agentic RAG
Corrective RAG
Adaptive RAG
리랭커
LECL
평가
프롬프트 작성

### LangGraph
에이전트간 대화 시뮬레이션(서브 그래프 패턴)
웹 검색 도구 에이전트
ReAct 에이전트


Bash를 도구로 사용하는 에이전트
모델이 모르는 문제 웹검색으로 답변받는 그래프

---

## History
- [x] PIL과 moviepy와 역할 차이
- [x] 외부 서비스 MCP 간단한 연동 데모
- [x] web -> cli -> JSON 줄 이벤트 -> SSE 데모
- [x] 장기 메모리 저장 및 조회 방법
- [x] sqllite에 저장하는 데이터
- [x] 메모리: InMemory, sqllite
- [x] 테디노트 Langchain, LangGraph 튜토리얼
- [x] 테디노트 유투브 강의 랭그래프 소스 코드로 정리하여 edu에 주입 (11.16_1)
- [x] HITL(review)를 적극적으로 활용
- [x] 노드 실행후 사용자 승인에 의해 노드 분기하는 로직
- [x] JobRegistry메커니즘을 이해하기 위한 간단한 예제 필요(ThreadExecutor 연동)
- [x] `def __call__(self, *args, **kwargs):`
	`raise GraphError(OFFLINE_MESSAGE)`
	`def __getattr__(self, name: str):`
- [x] json 읽기 쓰기 파일읽기 파일쓰기
- [x] uv run -m 과 uv run python의 차이
- [x] 유투브 음악 다운로드 프로그램
- [x] 별도 프로젝트 폴더로 구성
- [x] cli 방식 제거하고 fastapi 방식 사용시 문제되는 점 파악(동시 접속 처리등)
- [x] Tavliy extract를 WebBaseLoader로 대체 검증(p.287)
- [x] tavlily search와 extract 기능 확인 먼저 필요 
- [x] 주제, 키워드가 미치는 영향 먼저 확인 
- [x] 로그인한 사용자 정보 --> 이후 redux toolkit 전역 상태 관리 --> LangGraph 런타임 정보로 사용 
- [x] 프로젝트 산출물 저장(File Storage와 이원화)
- [x] 사용자 설정 
- [x] 기타 설정 
- [x] 프로젝트 DB 관리
- [x] OAuth2 로그인 사용자 DB 관리
- [x] 프로젝트 삭제 기능

---
데모를 만들고 데모를 기반으로 기능 추가 방식
웹 검색에서 원하는 정보가 나오지 않으면 검색어를 바꾸거나 다른 소스를 시도하는 것, API 호출이 실패하면 오류를 분석해 대체 경로를 찾는 것이다.


