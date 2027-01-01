
`rag` 모듈은 PDF를 검색할 수 있게 만드는 **색인**과, 질문에 답하는 **질의응답** 두 가지 일을 합니다. 이 일을 네 층이 나눠 맡습니다.

## 1. 네 층의 역할

식당에 비유하면 이렇습니다.

| 층 | 식당에서는 | 이 모듈에서 하는 일 | 주요 파일 |
|---|---|---|---|
| **presentation** | 홀 직원 | 브라우저의 요청을 받고 결과를 돌려준다 | [router.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/presentation/router.py) |
| **application** | 주방장 | 일의 순서를 정하고 지시한다 | [ingest.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/application/ingest.py), [graph.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/application/graph.py) |
| **domain** | 레시피와 재료 규격 | "조문이란 무엇인가" 같은 핵심 규칙과 데이터 모양을 정한다 | [model.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/domain/model.py), [articles.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/domain/articles.py) |
| **infrastructure** | 오븐과 냉장고 | PDF 읽기, 벡터 DB, LLM 같은 실제 도구를 다룬다 | [pdf.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/infrastructure/pdf.py), [chroma_index.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/infrastructure/chroma_index.py), [llm.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/infrastructure/llm.py) |

## 2. 흐름 ① 색인 만들기

화면에서 색인 버튼을 누르면 `POST /rag/constitution/index`가 불립니다.

```
[presentation]   router.build_index    로그인을 확인하고 일을 넘긴다
      ↓
[application]    reindex               이미 색인 중이면 거절한다
      ↓
[infrastructure] pdf.load_pages        PDF에서 쪽마다 글을 뽑는다
      ↓
[application]    ingest                아래 세 단계를 순서대로 시킨다
      ├─ [domain]         clean_page, split_articles   머리글을 지우고 조문으로 나눈다
      ├─ [application]    to_chunks                    800자가 넘는 조문만 더 나눈다
      └─ [infrastructure] ChromaIndex.replace          글을 벡터로 바꿔 저장한다
      ↓
[presentation]   쪽·조문·청크 수를 JSON으로 돌려준다
```

그동안 데이터는 이렇게 바뀝니다. 가운데 세 가지 모양을 모두 domain의 `model.py`가 정합니다.

```
PDF 파일 → PageText(쪽) → Article(조문) → Chunk(조각) → 벡터
```

벡터는 글의 뜻을 숫자 목록으로 바꾼 것입니다. 뜻이 비슷한 글은 숫자도 비슷해서, 질문과 가까운 조문을 찾을 수 있습니다.

## 3. 흐름 ② 질문에 답하기

`[대화]` 탭에서 질문하면 `POST /rag/constitution/chat`이 불립니다.

```
[presentation]   router.chat           로그인을 확인하고 질문을 꺼낸다
      ↓
[application]    service.py            질문이 1~500자인지, 색인이 있는지 검사한다
      ↓
[application]    graph.ask             LangGraph를 돌린다
      ├─ retrieve   [infrastructure] ChromaIndex.search로 조문 12개를 찾고
      │             점수가 0.45 이상인 것만 남긴다
      ├─ generate   남은 조문이 있으면 LLM에게 조문과 질문을 주고 답을 받는다
      └─ no_answer  하나도 없으면 LLM을 부르지 않고
                    "헌법 본문에서 찾지 못했습니다."로 답한다
      ↓
[presentation]   답을 조각조각 브라우저로 보낸다(SSE)
```

답은 완성될 때까지 기다리지 않고 `retrieved`(찾은 조문) → `delta`(답 조각, 여러 번) → `done`(전체 답) 순서로 나갑니다. 그래서 화면에 글이 조금씩 나타납니다.

## 4. 가장 중요한 부분: 주방장은 오븐의 상표를 모른다

`ingest`는 Chroma에 저장하지만, 코드에는 Chroma라는 말이 없습니다.

```python
def ingest(doc, pages, index: RagIndex, now):
    ...
    index.replace(chunks, {...})
```

세 곳이 역할을 나누기 때문입니다.

1. **domain이 약속을 정합니다.** `model.py`의 `RagIndex`는 "색인이라면 `status`, `search`, `replace`를 할 수 있어야 한다"는 약속만 적어 둔 것입니다(`Protocol`).
2. **infrastructure가 약속을 지킵니다.** `ChromaIndex`가 그 세 가지를 Chroma로 실제 구현합니다.
3. **조립하는 곳에서 연결합니다.** [default_deps.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/infrastructure/default_deps.py)가 진짜 색인, LLM, PDF 읽기를 `RagDeps`라는 묶음에 담아 application에 건넵니다.

그래서 코드가 서로를 아는 방향은 이렇습니다. 화살표는 "import한다"는 뜻입니다.

```
presentation ───→ application ───→ domain
                       ↑              ↑
infrastructure ────────┴──────────────┘
```

**domain은 바깥의 세 층을 모릅니다.** application도 infrastructure를 import하지 않습니다. 이 규칙은 `tests/test_isolation.py`가 자동으로 검사합니다.

좋은 점은 두 가지입니다.

- **도구를 바꾸기 쉽습니다.** 벡터 DB를 바꾸려면 새 구현을 만들고 `default_deps.py`의 연결을 바꾸면 됩니다. `ingest.py`와 `graph.py`는 그대로입니다. (CLI의 색인 명령은 `ChromaIndex`를 직접 쓰므로 그쪽도 고쳐야 합니다.)
- **테스트가 빠릅니다.** 가짜 색인과 가짜 LLM을 넣으면 실제 모델 없이 몇 초 만에 확인됩니다.

## 5. 고칠 때는 어디를 보나

| 하고 싶은 일 | 고칠 곳 |
|---|---|
| API 주소나 응답 모양 바꾸기 | presentation `router.py` |
| 찾는 조문 수, 점수 하한 바꾸기 | application `graph.py`의 `TOP_K`, `MIN_SCORE` |
| 답변 말투 바꾸기 | application `prompt.py` |
| 조문을 나누는 규칙 바꾸기 | domain `articles.py` |
| 임베딩 모델 바꾸기 | infrastructure `embeddings.py`(바꾼 뒤 다시 색인해야 함) |

헷갈릴 때는 이렇게 물어보세요. **웹 요청 이야기면 presentation, 일의 순서면 application, 헌법과 조문의 규칙이면 domain, 외부 도구 이야기면 infrastructure**입니다.

처음 읽는다면 `model.py` → `ingest.py` → `router.py` → `chroma_index.py` 순서를 추천합니다. `ingest.py`는 40줄인데 색인의 전체 순서가 다 보입니다.

---

Controller는 거의 그대로 옮겨 가고, **Service와 Repository는 각각 둘로 나뉩니다.**

| 스프링 | 이 프로젝트의 층 | 예시(`rag`) | 예시(쇼츠영상 `project`) |
|---|---|---|---|
| `@RestController` | presentation | `router.py` | `router.py` |
| `@Service` 중 **일의 순서** | application | `ingest.py`, `graph.py` | `service.py` |
| `@Service` 중 **업무 규칙** | domain | `articles.py` | `rules.py` |
| Repository **인터페이스** | domain | `RagIndex` | `ProjectRepository` |
| Repository **구현** | infrastructure | `ChromaIndex` | `SqlProjectRepository` |
| 외부 API 호출(`RestClient` 등) | infrastructure | `llm.py`, `pdf.py` | – |
| `@Entity` | infrastructure | – | `sql_models.py` |
| 업무용 객체 | domain | `Article`, `Chunk` | `model.py` |
| `@Configuration`, `@Bean` | 조립하는 곳 | `default_deps.py`, `api/app.py` | `api/app.py` |

스프링의 Repository와 가장 닮은 것은 `project` 모듈입니다. [약속](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/agent/pipeline/project/domain/repository.py)과 [SQL 구현](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/agent/pipeline/project/infrastructure/sql_repository.py)을 나란히 열어 보세요. `RagIndex`는 저장소가 벡터 DB일 뿐 하는 역할은 같습니다.

## Service가 둘로 나뉜다

스프링에서는 보통 한 메서드에 순서와 규칙을 함께 씁니다.

```java
@Service
public class RagService {
    public void ingest(...) {
        // 규칙: "제N조"로 시작하면 새 조문이다
        // 순서: 나누고 → 자르고 → 저장한다
    }
}
```

여기서는 둘을 떼어 놓습니다.

- **application `ingest.py`**: 나누고, 자르고, 저장하라고 **시키기만** 합니다.
- **domain `articles.py`**: "제N조로 시작하면 새 조문"이라는 **규칙만** 압니다. DB나 웹은 전혀 모릅니다.

그래서 규칙은 DB나 서버 없이 바로 테스트할 수 있습니다.

## Repository의 방향이 뒤집힌다

가장 큰 차이입니다. 화살표는 "import한다"는 뜻입니다.

```
스프링에서 흔한 구조    Controller → Service → Repository → DB

이 프로젝트            presentation → application → domain(약속)
                                                       ↑
                                       infrastructure(구현) → DB
```

흔한 구조에서는 Service가 `JpaRepository`처럼 DB 기술에 묶인 타입에 기댑니다. 여기서는 domain이 "저장할 수 있어야 한다"는 약속만 정하고, infrastructure가 거기에 맞춰 구현합니다. 그래서 DB를 바꿔도 application과 domain은 그대로입니다.

파이썬의 `Protocol`은 자바의 `interface`와 비슷합니다. 다만 `implements`를 쓰지 않아도 메서드 모양이 같으면 구현한 것으로 봅니다. 그래서 `ChromaIndex` 코드에는 `RagIndex`라는 이름이 상속으로 나오지 않습니다.

## `@Autowired`가 없다

스프링은 컨테이너가 객체를 자동으로 넣어 주지만, 여기서는 **함수 인자로 직접 건넵니다.**

```java
// 스프링: 컨테이너가 생성자에 넣어 준다
public RagService(RagIndex index) { this.index = index; }
```

```python
# 여기: 부르는 쪽이 넣어 준다
def ingest(doc, pages, index: RagIndex, now): ...
```

무엇을 넣을지는 [default_deps.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/rag/infrastructure/default_deps.py)가 정하고, [api/app.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/api/app.py#L179)가 처음 한 번만 만들어 계속 씁니다. 스프링의 `@Bean`이 기본적으로 하나만 만들어지는 것(싱글톤)과 같은 효과입니다.

## 참고: 스프링과 DDD는 반대말이 아니다

Controller·Service·Repository는 **역할 이름**이고, 이 프로젝트의 네 층은 **코드를 나누고 import 방향을 정하는 규칙**입니다. 스프링에서도 Repository 인터페이스를 domain 패키지에, JPA 구현을 infrastructure 패키지에 두면 똑같은 구조가 됩니다.

또 네 층으로 나누는 것은 DDD에서 자주 쓰는 구조일 뿐 DDD의 전부는 아닙니다. DDD의 핵심은 업무 규칙을 domain에 모으고, 코드에서도 "조문", "부칙"처럼 업무에서 쓰는 말을 그대로 쓰는 것입니다.

---

헷갈리는 것이 당연합니다. 스프링에서는 둘 다 `@Service` 안에 있던 코드니까요. 한 문장으로 가르면 이렇습니다.

> **domain은 판단하고, application은 시킨다.**

## 지금 여신 `login`으로 보기

[service.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/user/application/service.py)의 `login`에 줄마다 표시해 보겠습니다.

```python
def login(repos, req, now=None):
    error = validate_login(req)                    # domain에게 묻는다: 이 요청이 올바른가?
    if error:
        raise RequestError(error, "invalid")       # 답에 따라 멈춘다
    moment = now or datetime.now().astimezone()    # 바깥에서 현재 시각을 가져온다
    user, _created = repos.users.upsert_login(     # 저장소에게 시킨다: 저장해라
        normalize_login(req), moment)              # domain에게 묻는다: 저장할 모양은?
    return public_user(user)                       # domain에게 묻는다: 공개할 항목은?
```

`login`은 "구글만 된다", "이메일은 소문자로 바꾼다" 같은 내용을 **하나도 모릅니다.** 누구에게 어떤 순서로 물어보고 시킬지만 압니다. 그 내용은 모두 [domain/model.py](AI_AGENT_POC_SERVER/src/ai_agent_poc_server/modules/user/domain/model.py)에 있습니다.

## 구별하는 질문 두 개

**1. 저장소나 LLM 같은 바깥 도구가 있어야 하나?**
있어야 하면 application입니다. 넘겨받은 값만으로 답할 수 있으면 domain일 가능성이 큽니다.

**2. 업무 담당자에게 설명할 내용인가?**
"구글 계정만 받습니다"는 담당자가 정하는 규칙이라 domain입니다. "검사한 다음 저장합니다"는 처리 순서라 application입니다.

| 코드 | 바깥 도구 | 내용 | 층 |
|---|---|---|---|
| `validate_login` | 필요 없음 | 어떤 로그인을 받는가 | domain |
| `login` | 저장소 | 검사 → 저장 → 응답 순서 | application |
| `split_articles` | 필요 없음 | 무엇이 조문인가 | domain |
| `ingest` | 색인 | 나누기 → 자르기 → 저장 순서 | application |

## 스프링 코드를 나눌 때

`@Service` 메서드에서 이렇게 떼어 내면 됩니다.

```java
public User login(LoginRequest req) {
    if (!req.getProvider().equals("google")) throw ...;   // 판단 → domain
    String email = req.getEmail().trim().toLowerCase();   // 판단 → domain
    return userRepository.save(...);                      // 시키기 → application
}
```

대체로 `if`의 **조건과 계산**은 domain으로 가고, `repository.`나 `client.`를 **부르는 줄**은 application에 남습니다.

## 딱 떨어지지 않는 곳도 있다

이 프로젝트에도 기준대로만 나뉘지 않은 코드가 있습니다. 이것 때문에 더 헷갈리셨을 수 있습니다.

- **`to_chunks`(조문을 800자로 자르기)**: 넘겨받은 값만으로 계산하지만 application에 있습니다. LangChain의 글 나누기 도구를 쓰는데, 이 프로젝트의 domain에서는 그런 라이브러리를 쓸 수 없기 때문입니다.
- **`normalize_question`(질문은 1~500자)**: `validate_login`과 비슷한 검사인데 application에 있습니다. domain에 두어도 이상하지 않습니다.
- **`MIN_SCORE`(0.45점 미만은 버린다)**: 업무 규칙으로도, 검색 설정값으로도 볼 수 있습니다. 여기서는 application에 있습니다.

이런 경우는 정답이 하나가 아니라 팀이 정하기 나름입니다. 애매하면 우선 application에 두고, 같은 판단이 여러 곳에서 필요해지면 domain으로 옮기면 됩니다.

## 연습

`user_exists`는 왜 application에 있을까요?

```python
def user_exists(users, user_id):
    return valid_id(user_id) and users.get(user_id) is not None
```

<details>
<summary>답</summary>

사용자가 있는지 알려면 저장소(`users.get`)에 물어봐야 하기 때문입니다. 넘겨받은 값만으로는 답할 수 없습니다. 반면 그 안의 `valid_id`(id 형식이 맞는가)는 값만 보고 판단합니다. 여러 모듈이 함께 쓰는 검사라 domain이 아니라 `shared`에 있습니다.

</details>

---

**읽는 순서로는 괜찮습니다.** 다만 실행 흐름으로 생각하면 한 군데가 다릅니다. **domain은 infrastructure를 부르지 않습니다.** 둘 다 application이 부릅니다.

```
presentation → application ─┬→ domain          (판단해 줘)
                            └→ infrastructure  (저장해 줘)
```

`login`을 실행 순서대로 펼치면 이렇습니다.

```
1. presentation     post_login        요청을 받는다
2. application      login             순서를 이끈다
3.   domain           validate_login    → 결과를 돌려주고 끝
4.   domain           normalize_login   → 결과를 돌려주고 끝
5.   infrastructure   upsert_login      → 저장하고 끝
6.   domain           public_user       → 결과를 돌려주고 끝
7. presentation     응답을 보낸다
```

domain은 중간에 거쳐 가는 층이 아니라, application이 **필요할 때마다 물어보고 돌아오는 곳**입니다. 그래서 6번처럼 저장한 뒤에 다시 부르기도 합니다.

## 순서는 무엇을 보느냐에 따라 다르다

| 무엇을 보나 | 순서 |
|---|---|
| **실행**(누가 누구를 부르나) | presentation → application → domain과 infrastructure를 번갈아 |
| **import**(누가 누구를 아나) | presentation → application → domain ← infrastructure |
| **읽기**(이해하기 쉬운 순서) | 아래 두 가지 중 하나 |

import에서 infrastructure의 화살표가 거꾸로인 이유는, domain이 정한 약속(`UserRepository`)에 맞춰 infrastructure가 구현하기 때문입니다. application도 실행할 때는 `SqlUserRepository`를 부르지만, 코드에는 `UserRepository`라는 약속만 적혀 있습니다.

## 어떤 순서로 읽을까

- **기능 하나가 어떻게 도는지 볼 때**: 말씀하신 presentation → application → domain → infrastructure. 스프링에서 읽던 방식과 비슷해서 편합니다.
- **처음 보는 모듈을 파악할 때**: domain → application → infrastructure → presentation. 무엇을 다루는 모듈인지 먼저 알고 들어갑니다.

지금은 말씀하신 순서로 시작하셔도 좋습니다. **application에서 domain과 infrastructure로 갈라진다**는 것만 기억하세요.

직접 확인하려면 `login`의 첫 줄에 breakpoint를 찍고 로그인해 보세요. `F11`로 함수 안에 들어갈 때마다 `domain/model.py`와 `infrastructure/sql_repository.py`를 오가는 것이 보입니다.