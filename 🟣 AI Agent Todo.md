
## 고도화

#### 1. LangGraph
- [ ] 이미지 편집에서 이미지 바꾸기(LLM 재수정, pixabay)
- [ ] 웹검색으로 토대로 LLM의 답변 보강
- [ ] Bash를 도구로 사용하는 에이전트
- [ ] 장기메모리(store)에 저장해야할 사항과 checkpointer(새대화)에 저장해야할 사항
- [ ] Tavliy extract를 WebBaseLoader로 대체 검증(p.287)
- [ ] 현재 페이지 코드를 기반으로 코드작성 및 수정
- [ ] 모델이 모르는 문제 웹검색으로 답변받는 그래프

#### 2. Next.js
- [ ] Mock 임시 데이터 제거
- [ ] 각 step시 다른 step 비활성화
- [ ] 완료 영상 목록 따로 메뉴로
- [ ] 쇼츠 생성 중 작업 진행율 보여주기
- [ ] 모델 토큰 사용량 통계 페이지
- [ ] 유저가 토큰 사용량 확인하는 페이지
- [ ] 스트리밍중 토큰 사용량 확인
- [ ] 이벤트 스트리밍: astream_events, 도구 진행 상황 표시

#### 3. Database
- [ ] 프로젝트 DB 관리
- [ ] OAuth2 로그인 사용자 DB 관리
- [ ] 프로젝트 삭제 기능 --> 생성파일은 유지

#### 4. LLM
- [ ] LLM 메모리 절약 위한 설정 소스내 확인
- [ ] 시스템 프롬프트와 프롬프트 모듈화
- [x] 동영상 생성 모델 연동
- [ ] 이미지 모델도 언어모델처럼 서버로 초기화

#### 5. 기타
- [ ] 쿼리 Rewrite 모듈
- [ ] 자막 대응하면 이미지 연결
- [ ] 자막 수정
- [ ] 그래프 내부 작업 현황 web에 출력
- [ ] 테디노트 GoogleNews
- [ ] LangGraph를 SDK 버전, SDK마저 없는 버전으로 구현해보기
- [x] 별도 프로젝트 폴더로 구성
- [ ] Youtube Data API 활용
- [ ] cli 방식 제거하고 fastapi 방식 사용시 문제되는 점 파악(동시 접속 처리등)

---
## 추후
- [ ] 테디노트 유틸성 메서드 별도 정리
- [ ] aws로 서비스화
- [ ] 테디노트 밋업 PDF 자료
- [ ] 유투브 음악 다운로드 프로그램

---
## 파이썬 문법
- [ ] GraphError 역할외 파이썬 예외클래스 정의하여 사용하는 방법
- [x] `def __call__(self, *args, **kwargs):`
	`raise GraphError(OFFLINE_MESSAGE)`
	`def __getattr__(self, name: str):`
- [x] json 읽기 쓰기 파일읽기 파일쓰기
- [x] uv run -m 과 uv run python의 차이
- [ ] 파이썬 예외 처리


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

---
#### 12월 2일
- [ ] CLI를 FastAPI 기반으로
- [ ] demo_fsd 프로젝트
- [ ] Youtube Data API 사용해보기
- [ ] postgreSQL crud 데모
