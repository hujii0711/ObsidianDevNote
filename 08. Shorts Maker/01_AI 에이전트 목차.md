
## **PART 01. LLM과 LangChain 기초**
  
### **CHAPTER 01. LLM과 RAG 기본 개념**
  
1. LLM의 개념과 동작 원리
2. RAG를 사용하는 이유
3. RAG의 주요 기능과 장점
4. LLM의 입출력 구조
5. 토큰과 토큰 계산
6. 모델별 토큰 사용량 및 비용
7. 컨텍스트 윈도우 이해
8. Jupyter Notebook 사용법
  
### **CHAPTER 02. 개발 환경 및 기본 설정**
  
1. Python 개발 환경 설정
2. Windows 환경 설정
3. macOS 환경 설정
4. LangChain 설치 및 기본 구성
5. OpenAI API 키 발급 및 설정
6. LangSmith 키 발급 및 설정
7. LangSmith 추적 환경 구성
  
### **CHAPTER 03. LLM 모델 활용**
  
1. Chat Model의 기본 구조
2. ChatOpenAI 주요 매개변수
3. 모델의 입출력 및 응답 처리
4. 멀티모달 모델 활용
5. Google Generative AI 및 Gemini
6. Hugging Face Inference API
7. Hugging Face 원격 추론 엔드포인트
8. Hugging Face 로컬 모델 및 파이프라인
9. Ollama 모델 활용
10. GPT4All 모델 활용
11. Llama CPP 모델 활용
12. Claude 및 기타 LLM 모델 활용
13. 비디오 질의응답 모델 활용
14. 모델 캐싱
15. 모델 직렬화 및 역직렬화
16. 토큰 사용량 확인
  
### **CHAPTER 04. 프롬프트 엔지니어링**
  
1. 프롬프트의 구조와 작성 방법
2. PromptTemplate
3. ChatPromptTemplate
4. 프롬프트 부분 변수 활용
5. MessagesPlaceholder
6. Few-Shot Prompting
7. FewShotPromptTemplate
8. FewShotChatMessagePromptTemplate
9. 예제 선택기와 동적 예제 구성
10. YAML 기반 프롬프트 로드
11. LangChain Hub 활용
12. 프롬프트 공유 및 사용자 정의 프롬프트 업로드
  
### **CHAPTER 05. 출력 파서와 구조화된 출력**
  
1. Output Parser의 개념
2. PydanticOutputParser
3. with_structured_output()
4. 구조화된 출력 파서
5. JSON 출력 파서
6. CommaSeparatedListOutputParser
7. Pandas DataFrame 출력 파서
8. 날짜 형식 출력 파서
9. Enum 출력 파서
10. 출력 수정 파서
11. 출력 파서의 체인 연결
12. LangSmith를 활용한 출력 과정 추적
  
### **CHAPTER 06. LCEL과 Runnable**
  
1. LCEL의 개념과 기본 문법
2. Runnable 인터페이스
3. Runnable 실행 메서드
- invoke()
- batch()
- stream()
- 비동기 실행
4. RunnablePassthrough
5. RunnableLambda
6. RunnableParallel
7. RunnableBranch
8. Runnable 구조 및 그래프 확인
9. Runnable 체인 라우팅
10. 동적 설정과 Runtime Arguments
11. @chain 데코레이터
12. 사용자 정의 Generator
13. 폴백 모델 설정
14. 체인 내 Runnable 구성 및 조합
  
### **CHAPTER 07. Chain 구성과 활용**
  
1. Chain의 구조와 기본 원리
2. 프롬프트와 모델 연결
3. 구조화된 출력 체인
4. 문서 요약 체인
5. Stuff 방식
6. Map-Reduce 방식
7. Map-Refine 방식
8. Chain of Density(CoD)
9. Clustering-Map-Refine 방식
10. SQL 쿼리 생성 체인
11. 체인 간 데이터 전달 및 연결
  
### **CHAPTER 08. 대화 메모리와 대화 이력 관리**
  
1. 메모리의 개념과 구조
2. ConversationBufferMemory
3. ConversationBufferWindowMemory
4. ConversationTokenBufferMemory
5. ConversationEntityMemory
6. Conversation Knowledge Graph Memory
7. ConversationSummaryMemory
8. VectorStoreRetrieverMemory
9. LCEL 체인에 메모리 추가
10. RunnableWithMessageHistory
11. ChatMessageHistory 활용
12. SQLite에 대화 이력 저장
13. 일반 변수 및 휘발성 메모리 활용
  
## **PART 02. 데이터 처리와 RAG 검색 기반 구축**
  
### **CHAPTER 09. Document와 문서 로더**
  
1. Document의 구조와 Metadata
2. Document Loader의 기본 구조
3. PDF 문서 로드
4. HWP 문서 로드
5. CSV 및 DataFrame 로드
6. Excel 문서 로드
7. Word 문서 로드
8. PowerPoint 문서 로드
9. 텍스트 파일 로드
10. JSON 파일 로드
11. 웹 문서 로드
12. DirectoryLoader
13. Arxiv 문서 로드
14. Upstage Document Parse
15. LlamaParse
16. 문서 레이아웃 분석 및 파싱
  
### **CHAPTER 10. 텍스트 분할(Text Splitter)**
  
1. 텍스트 분할의 필요성
2. CharacterTextSplitter
3. RecursiveCharacterTextSplitter
4. TokenTextSplitter
5. Semantic Chunking
6. 코드 분할
7. Markdown Header 기반 분할
8. HTML Header 기반 분할
9. JSON 기반 분할
10. Chunk 크기와 Overlap 설정
11. 문서 유형별 분할 전략
  
### **CHAPTER 11. 임베딩(Embedding)**
  
1. 임베딩의 개념과 원리
2. 임베딩 벡터의 구조
3. OpenAIEmbeddings
4. CacheBackedEmbeddings
5. HuggingFaceEmbeddings
6. UpstageEmbeddings
7. OllamaEmbeddings
8. GPT4All Embeddings
9. Llama CPP Embeddings
10. 임베딩 모델별 특성 비교
  
### **CHAPTER 12. 벡터 스토어(Vector Store)**
  
1. 벡터 스토어의 개념
2. 벡터 저장 및 검색 구조
3. Chroma
4. FAISS
5. Pinecone
6. Metadata 기반 검색
7. 유사도 검색 및 검색 결과 확인
  
### **CHAPTER 13. Retriever와 검색 전략**
  
1. Retriever의 개념과 구조
2. VectorStore 기반 Retriever
3. BM25 검색
4. 한글 형태소 분석기 기반 검색
5. Hybrid Search
6. Ensemble Retriever
7. Convex Combination 기반 검색
8. Multi-Query Retriever
9. Multi-Vector Retriever
10. Parent Document Retriever
11. Self-Query Retriever
12. Time-Weighted Retriever
13. Contextual Compression Retriever
14. Long Context Reordering
15. 검색 결과의 문서 압축 및 재정렬
  
### **CHAPTER 14. Reranker와 검색 결과 최적화**
  
1. Reranker의 개념과 필요성
2. Bi-Encoder와 Cross-Encoder
3. Cross Encoder Reranker
4. Cohere Reranker
5. Jina Reranker
6. FlashRank Reranker
7. 검색 결과 순위 재조정
8. Retriever와 Reranker 결합
  
## **PART 03. RAG 파이프라인 설계와 고급 RAG**
  
### **CHAPTER 15. 기본 RAG 시스템 구축**
  
1. RAG 아키텍처 이해
2. RAG 처리 과정
3. 문서 로드 및 전처리
4. 텍스트 분할
5. 임베딩 생성
6. 벡터 스토어 저장
7. 사용자 질문 검색
8. 검색 결과와 프롬프트 결합
9. LLM 답변 생성
10. PDF 문서 기반 QA 시스템
11. 웹 문서 및 뉴스 기사 기반 QA
12. RAG 챗봇 구현
13. 답변 출처 및 인용 처리
14. 대화 이력을 기억하는 RAG
  
### **CHAPTER 16. 고급 RAG 아키텍처**
  
1. Naive RAG
2. Advanced RAG
3. Modular RAG
4. Query Transformation
5. Query Rewrite
6. Multi-Query Retrieval
7. Contextual Compression
8. RAPTOR
9. Hierarchical Retrieval
10. CRAG(Corrective RAG)
11. Self-RAG
12. Adaptive RAG
13. Agentic RAG
14. RAG 파이프라인의 전략별 비교
  
### **CHAPTER 17. RAG 평가와 품질 개선**
  
1. RAG 평가의 필요성
2. 평가 데이터셋 구성
3. 합성 테스트 데이터셋 생성
4. RAGAS 평가
5. Retrieval 평가
6. Generation 평가
7. Context Precision 및 Context Recall
8. Faithfulness 평가
9. Answer Relevancy 평가
10. LLM-as-Judge
11. 임베딩 기반 평가
12. ROUGE, BLEU, METEOR, SemScore
13. 사용자 정의 평가자
14. 휴리스틱 기반 평가
15. Groundedness 평가
16. Pairwise 평가
17. 요약 결과 평가
18. 실험 결과 비교 및 반복 평가
19. LangSmith 온라인 평가 자동화
20. 프롬프트 최적화
  
## **PART 04. AI Agent 기본 구조와 구현**
  
### **CHAPTER 18. Agent의 개념과 아키텍처**
  
1. AI Agent의 개념
2. LLM과 Agent의 차이
3. Agent의 기본 구조
4. Agent의 동작 과정
5. Model과 Tool의 관계
6. AgentExecutor
7. 에이전트의 반복 실행과 중간 단계
8. 다양한 LLM을 활용한 Agent
9. Agent의 메모리와 대화 이력
10. Agent 스트리밍 출력
  
### **CHAPTER 19. Tool과 Tool Calling**
  
1. Tool의 개념과 역할
2. LangChain 기본 제공 Tool
3. 사용자 정의 Tool 생성
4. Tool Binding
5. Tool Calling의 실행 과정
6. Tool 입력 및 출력 스키마
7. Tool 오류 처리
8. Toolkit 활용
9. 여러 Tool 연결 및 조합
10. LLM과 Tool의 연동
  
### **CHAPTER 20. Agent 설계 패턴**
  
1. ReAct Agent
2. Tool Calling Agent
3. 반복 실행 및 결과 검증
4. Plan-and-Execute
5. Reflection 및 Self-Correction
6. Human-in-the-Loop Agent
7. Agentic RAG
8. Router Agent
9. 멀티 에이전트 기본 구조
  
### **CHAPTER 21. Agent 실전 활용**
  
1. 웹 검색 Agent
2. CSV 및 Excel 데이터 분석 Agent
3. SQL 데이터베이스 연동 Agent
4. 파일 관리 자동화 Agent
5. 이메일 업무 자동화 Agent
6. 보고서 작성 Agent
7. 이미지 생성 Agent
8. 도구를 활용한 토론 Agent
9. 사용자 요구사항 기반 메타 프롬프트 생성 Agent
10. 연구 및 정보 수집 Agent(STORM 개념)
  
## **PART 05. LangGraph 기초와 그래프 설계**
  
### **CHAPTER 22. LangGraph의 개념과 아키텍처**
  
1. LangGraph의 필요성
2. LangChain Agent와 LangGraph의 차이
3. LangGraph의 주요 구성 요소
4. StateGraph
5. State
6. Node
7. Edge
8. Conditional Edge
9. Graph Compile 및 실행
10. Send API
11. Command API
12. 재귀 실행 제한
  
### **CHAPTER 23. LangGraph 기본 그래프 구현**
  
1. 기본 그래프 생성
2. State 정의 및 관리
3. Node 구현
4. Edge 연결
5. 조건부 분기
6. 그래프 실행 및 결과 확인
7. LangGraph 기반 챗봇 구축
8. LangGraph 기반 Agent 구축
9. 그래프 상태 업데이트
10. Python 비동기 문법 및 병렬 처리
  
### **CHAPTER 24. LangGraph 실행과 스트리밍**
  
1. LangGraph 실행 구조
2. Stream Mode
3. Values 모드
4. Updates 모드
5. Messages 모드
6. Custom 모드
7. Debug 모드
8. 노드별 스트리밍
9. 특정 노드 출력 스트리밍
10. Tool Calling 스트리밍
11. Subgraph 스트리밍
12. StreamEvent 유형
13. 사용자 정의 태그 필터링
  
### **CHAPTER 25. LangGraph 상태 관리와 메모리**
  
1. Checkpointer의 개념
2. Thread ID와 대화 세션
3. MemorySaver
4. 단기 메모리 관리
5. 대화 이력 저장 및 복원
6. Tool과 메모리 결합
7. 메시지 트리밍
8. RemoveMessage
9. 대화 요약 및 컨텍스트 압축
10. 영구 저장소 기반 메모리
11. 멀티턴 대화 관리
  
### **CHAPTER 26. Human-in-the-Loop와 상태 제어**
  
1. HITL의 개념과 필요성
2. Interrupt 기본 구조
3. Interrupt와 Resume
4. 승인 및 거부 처리
5. 사용자 입력을 통한 작업 수정
6. 다중 작업 승인
7. 조건부 승인 정책
8. HITL 실행 라이프사이클
9. 그래프 상태 수동 업데이트
10. 사람의 개입으로 검색 결과 수정
11. Checkpoint와 State Snapshot
12. Replay 및 과거 상태 재실행
13. HumanRequest 패턴
14. HITL 설계 모범 사례
  
### **CHAPTER 27. ToolNode와 그래프 도구 연동**
  
1. ToolNode의 구조
2. Tool 정의
3. ToolNode 수동 호출
4. LLM과 ToolNode 연결
5. Agent Graph와 ToolNode 연결
6. 도구 호출 후 메시지 구조
7. 도구 오류 처리
8. Tool에서 Graph State 접근
9. BasicToolNode 직접 구현
  
### **CHAPTER 28. 병렬 실행과 Subgraph**
  
1. Fan-out / Fan-in 패턴
2. 병렬 노드 실행
3. 다단계 Fan-out / Fan-in
4. 동적 병렬 실행
5. 조건부 분기 및 경로 제어
6. 병렬 실행 결과 통합
7. Subgraph의 개념
8. Subgraph 생성 및 연결
9. 부모·자식 그래프 구조
10. 공통 State Schema 활용
11. 서로 다른 State Schema 연결
12. Subgraph 입력 및 출력 변환
  
## **PART 06. LangGraph 고급 Agent 설계**
  
### **CHAPTER 29. Agent 실행 구조와 Runtime**
  
1. LangGraph Agent의 기본 구조
2. Model 설정
3. Prompt 설정
4. Runtime의 개념
5. Tool에서 Runtime 접근
6. Middleware에서 Runtime 접근
7. 사용자 컨텍스트 기반 Agent
8. Runtime 실전 패턴
9. 구조화된 출력
10. ProviderStrategy
11. ToolStrategy
12. 구조화된 출력 오류 처리
  
### **CHAPTER 30. Middleware와 Context Engineering**
  
1. Middleware의 개념과 역할
2. Middleware 기본 구조
3. 내장 Middleware
4. Custom Middleware
5. Middleware 실행 순서
6. Context Engineering의 개념
7. Context의 종류
8. Data Source 관리
9. Model Context
10. Tool Context
11. Lifecycle Context
12. 다층 Context Engineering
  
### **CHAPTER 31. Guardrails와 Agent 안전성**
  
1. Guardrails의 개념과 필요성
2. Guardrails의 두 가지 접근 방식
3. 내장 Guardrails
4. Custom Guardrails
5. Human-in-the-Loop와 Guardrails
6. 다중 Guardrails 결합
7. 보안 고객 서비스 Agent 구현
8. Guardrails 설계 모범 사례
  
### **CHAPTER 32. 멀티 에이전트 아키텍처**
  
1. 멀티 에이전트의 개념과 필요성
2. 멀티 에이전트 구성 요소
3. Fan-out / Fan-in 기반 협업
4. Supervisor 패턴
5. Custom Supervisor 구현
6. 전문가 협업 네트워크 패턴
7. 계층적 에이전트 패턴
8. 작업 위임 및 분배
9. 전문 Worker Agent 구성
10. Super-Graph 구성
11. 멀티 에이전트 협업 및 결과 통합
12. 고객 지원 시스템 구현
13. 연구를 위한 멀티 에이전트 시스템
  
### **CHAPTER 33. MCP와 Agent 연동**
  
1. MCP의 개념과 아키텍처
2. MCP Server의 구조
3. MCP Tool의 제공 방식
4. MCP 패키지 설치
5. 기본 MCP Server 생성
6. MultiServerMCPClient
7. LangGraph Agent와 MCP 통합
8. ToolNode와 MCP 통합
9. 외부 MCP Server 연결
10. 서드파티 MCP Tool 활용
  
## **PART 07. AI Agent 서비스 구현 및 배포**
  
### **CHAPTER 34. Agent UI 개발**
  
1. Agent UI의 구조
2. 대화형 Chat UI 구현
3. Agent 실행 상태 표시
4. 중간 실행 과정 스트리밍
5. Tool 호출 및 실행 결과 표시
6. Human-in-the-Loop 승인 UI
7. LangGraph Agent Chat UI
8. langgraph.json 설정
9. Agent 로컬 테스트
10. LangGraph 개발 서버 실행
11. Agent Chat UI 연결 및 테스트
  
### **CHAPTER 35. AI Agent 서비스 구현**
  
1. Streamlit 기본 웹 앱 구현
2. LangChain 체인 연결
3. 프롬프트 선택 기능
4. 모델 변경 기능
5. RAG 챗봇 서비스
6. 멀티모달 챗봇 서비스
7. 이메일 업무 자동화 서비스
8. 파일 기반 질의응답 서비스
9. Agent 기반 업무 자동화 서비스
  
### **CHAPTER 36. 서비스 배포와 운영**
  
1. 서비스 배포 아키텍처
2. Streamlit 배포
3. GitHub 기반 배포 관리
4. LangServe
5. LangChain 모델 서빙
6. Ngrok을 활용한 외부 접근
7. LangGraph 개발 서버 운영
8. 서비스 설정 및 환경 변수 관리
9. 배포 후 기능 테스트
10. 서비스 수정 및 변경 사항 관리
  
# **통합 과정의 학습 흐름**
  
전체 목차를 학습 관점에서 정리하면 다음과 같습니다.
  
## **AI Agent 학습 로드맵**
  
1. **LLM 및 LangChain 기초**
  
LLM, Prompt, Model, LCEL, Runnable, Chain
2. **RAG 데이터 처리 기반**
  
Document Loader, Text Splitter, Embedding, Vector Store, Retriever
3. **RAG 파이프라인과 평가**
  
Naive RAG, Advanced RAG, Reranker, RAGAS, LangSmith
4. **AI Agent 기본 구조**
  
Tool Calling, Agent 패턴, 업무 자동화
5. **LangGraph 기초**
  
State, Node, Edge, Graph, Streaming, Memory
6. **LangGraph 고급 설계**
  
HITL, ToolNode, Subgraph, Middleware, Guardrails
7. **고급 Agent 아키텍처**
  
멀티 에이전트, Supervisor, Network, Hierarchical, MCP
8. **서비스 구현 및 배포**
  
Agent UI, Streamlit, LangServe, LangGraph Server
  
## **중복 제거 및 재구성 기준**
  
| 기존에 중복되던 영역 | 통합한 위치 |
| ----------------------------------- | ---------- |
| LangChain 시작하기 및 LCEL | CH01\~CH07 |
| 프롬프트 및 출력 파서 | CH04\~CH05 |
| 모델 활용 및 로컬 LLM | CH03 |
| LangChain Memory 및 LangGraph Memory | CH08, CH25 |
| 문서 로더 및 텍스트 분할 | CH09\~CH10 |
| Embedding 및 Vector Store | CH11\~CH12 |
| Retriever 및 Reranker | CH13\~CH14 |
| RAG 및 Advanced RAG | CH15\~CH16 |
| RAGAS 및 LangSmith 평가 | CH17 |
| Agent, Tool, Tool Calling | CH18\~CH21 |
| LangGraph 기본 구조 및 실행 | CH22\~CH24 |
| HITL 및 상태 수정 | CH26 |
| ToolNode 및 Subgraph | CH27\~CH28 |
| Runtime, Middleware, Guardrails | CH29\~CH31 |
| 멀티 에이전트 패턴 | CH32 |
| MCP | CH33 |
| UI 및 배포 | CH34\~CH36 |
  
**재구성에서 중요한 점은 LangChain과 LangGraph의 메모리를 하나의 구현으로 취급하지 않았다는 것입니다.** 기존 LangChain의 Memory와 RunnableWithMessageHistory는 CH08에, LangGraph의 Checkpointer와 Thread 기반 상태 관리는 CH25에 배치했습니다.
  
또한 Agentic RAG는 RAG 관점에서는 CH16에서 다루고, 실제 도구를 선택하고 실행하는 Agent 구조는 CH20에서 다루도록 역할을 구분했습니다.
  
이 목차는 원본 문서의 주제를 최대한 보존하면서 중복을 통합한 **36개 챕터, 7개 파트 구성**입니다. 실제 학습 자료를 만들 때는 이 목차를 기준으로 기초 개념 → 핵심 구현 → 고급 아키텍처 → 실전 서비스 순서로 진행하는 것이 적절합니다.
  
---
  
# AI Agent 통합 학습 CHAPTER 목차
  
## PART 01. LLM과 LangChain 기초
  
- CHAPTER 01. LLM과 RAG 기본 개념
- CHAPTER 02. 개발 환경 및 기본 설정
- CHAPTER 03. LLM 모델 활용
- CHAPTER 04. 프롬프트 엔지니어링
- CHAPTER 05. 출력 파서와 구조화된 출력
- CHAPTER 06. LCEL과 Runnable
- CHAPTER 07. Chain 구성과 활용
- CHAPTER 08. 대화 메모리와 대화 이력 관리
  
## PART 02. 데이터 처리와 RAG 검색 기반 구축
  
- CHAPTER 09. Document와 문서 로더
- CHAPTER 10. 텍스트 분할(Text Splitter)
- CHAPTER 11. 임베딩(Embedding)
- CHAPTER 12. 벡터 스토어(Vector Store)
- CHAPTER 13. Retriever와 검색 전략
- CHAPTER 14. Reranker와 검색 결과 최적화
  
## PART 03. RAG 파이프라인 설계와 고급 RAG
  
- CHAPTER 15. 기본 RAG 시스템 구축
- CHAPTER 16. 고급 RAG 아키텍처
- CHAPTER 17. RAG 평가와 품질 개선
  
## PART 04. AI Agent 기본 구조와 구현
  
- CHAPTER 18. Agent의 개념과 아키텍처
- CHAPTER 19. Tool과 Tool Calling
- CHAPTER 20. Agent 설계 패턴
- CHAPTER 21. Agent 실전 활용
  
## PART 05. LangGraph 기초와 그래프 설계
  
- CHAPTER 22. LangGraph의 개념과 아키텍처
- CHAPTER 23. LangGraph 기본 그래프 구현
- CHAPTER 24. LangGraph 실행과 스트리밍
- CHAPTER 25. LangGraph 상태 관리와 메모리
- CHAPTER 26. Human-in-the-Loop와 상태 제어
- CHAPTER 27. ToolNode와 그래프 도구 연동
- CHAPTER 28. 병렬 실행과 Subgraph
  
## PART 06. LangGraph 고급 Agent 설계
  
- CHAPTER 29. Agent 실행 구조와 Runtime
- CHAPTER 30. Middleware와 Context Engineering
- CHAPTER 31. Guardrails와 Agent 안전성
- CHAPTER 32. 멀티 에이전트 아키텍처
- CHAPTER 33. MCP와 Agent 연동
  
## PART 07. AI Agent 서비스 구현 및 배포
  
- CHAPTER 34. Agent UI 개발
- CHAPTER 35. AI Agent 서비스 구현
- CHAPTER 36. 서비스 배포와 운영