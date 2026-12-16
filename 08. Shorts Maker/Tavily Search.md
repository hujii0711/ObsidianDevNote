
두 호출은 `client.search()`라는 같은 함수를 부르고, 옵션만 다릅니다.

## 두 검색의 차이

|         | 첫 번째 (`response`)    | 두 번째 (`news`)    |
| ------- | -------------------- | ---------------- |
| 용도      | 일반 웹 검색              | 최근 뉴스 검색         |
| `topic` | 생략 (기본값 `"general"`) | `"news"`         |
| 기간 제한   | 없음                   | 최근 7일            |
| 요약 답변   | 없음                   | 있음 (`answer` 필드) |
| 결과 성격   | 블로그, 문서, 위키 등        | 언론사, 뉴스 사이트 중심   |

첫 번째는 "LangGraph가 뭔가"처럼 시간과 무관한 개념 질문에 맞습니다. 두 번째는 "최신 동향"처럼 최근 소식이 필요한 질문에 맞습니다.

## 옵션 설명

**공통 옵션**
- **`query`**: 검색어입니다. 필수입니다.
- **`max_results`**: 반환할 결과 개수입니다. 기본값은 5이고, 최대 20까지 지정할 수 있습니다. 많을수록 응답이 커지고, LLM에 넘길 때 토큰도 늘어납니다.
- **`search_depth`**: 검색 깊이입니다.
  - `"basic"`은 빠르고 크레딧 1개를 씁니다. 본문 요약(`content`)은 한 덩어리로 나옵니다.
  - `"advanced"`는 더 느리지만 관련도가 높은 구절을 뽑아 줍니다. 크레딧 2개를 씁니다.
  - 두 번째 호출은 생략했으므로 기본값 `"basic"`이 적용됩니다.

**뉴스 검색 옵션**
- **`topic`**: 검색 범위입니다. `"general"`(기본값), `"news"`, `"finance"`가 있습니다. `"news"`로 지정하면 뉴스 소스를 우선하고, 결과에 `published_date` 필드가 붙습니다.
- **`days`**: 최근 며칠 이내 기사만 가져옵니다. `topic="news"`일 때만 적용됩니다. 기본값은 3입니다. 최신 라이브러리에서는 `time_range="week"`나 `start_date`/`end_date`를 쓰기도 합니다.
- **`include_answer`**: 검색 결과를 바탕으로 Tavily가 만든 요약 답변을 `response["answer"]`에 넣어 줍니다.
  - `True`는 `"basic"`과 같고 짧은 답변입니다.
  - `"advanced"`는 더 상세한 답변입니다.
  - 기본값은 `False`입니다.
  - 실행 결과에서 요약이 영어로 나온 것처럼, 답변 언어는 검색어 언어와 무관할 수 있습니다.

## 자주 쓰는 그 밖의 옵션
- **`include_domains` / `exclude_domains`**: 특정 사이트만 검색하거나 제외합니다. 예: `include_domains=["github.com"]`
- **`include_raw_content`**: 페이지 전체 본문을 가져옵니다. RAG에 쓸 때 유용합니다.
- **`include_images`**: 관련 이미지 URL도 반환합니다.

## 정리
- 개념이나 정보를 찾을 때는 첫 번째처럼 `topic` 없이 검색합니다.
- 최근 소식이 필요하면 `topic="news"`에 `days`를 지정합니다.
- LLM을 거치지 않고 바로 답을 보여 주고 싶다면 `include_answer`를 켭니다. 에이전트처럼 LLM이 직접 결과를 읽고 답한다면 꺼도 됩니다.

옵션 기본값과 이름은 `tavily-python` 버전에 따라 조금 다를 수 있습니다. 정확한 값은 Tavily 공식 문서의 Search API 항목에서 확인하세요.


---

결과는 **파이썬 딕셔너리**입니다. 방금 같은 옵션으로 호출한 실제 응답을 줄이면 이렇습니다.

```python
{
    "query": "AI 에이전트 최신 동향",
    "follow_up_questions": None,
    "answer": None,               # include_answer를 안 켜서 None
    "images": [],                 # include_images를 안 켜서 빈 리스트
    "results": [                  # 검색 결과 (max_results=3 → 3개)
        {
            "title": "Google, 일상 업무 자동화하는 Gemini AI 에이전트 출시 By Investing.com",
            "url": "https://kr.investing.com/news/stock-market-news/article-2209435",
            "content": "Investing.com - Google이 Gemini를 대화형 AI에서 ...",
            "score": 0.6288634,
            "raw_content": None,
            "published_date": "Mon, 14 Dec 2026 17:08:42 GMT",
            "id": "667689-00"
        },
        {...},  # 두 번째 기사
        {...}   # 세 번째 결과
    ],
    "response_time": 0.01,
    "request_id": "26b6ed82-064f-4378-9875-b95244b7b0ca"
}
```

## 최상위 키

| 키 | 의미 |
|---|---|
| `query` | 보낸 검색어 |
| `results` | 검색 결과 리스트 |
| `answer` | 요약 답변. `include_answer=True`일 때만 채워짐 |
| `images` | 이미지 목록. `include_images=True`일 때만 채워짐 |
| `follow_up_questions` | 후속 질문. 이번에는 `None` |
| `response_time` | 응답 시간(초) |
| `request_id` | 요청 식별자 |

## `results` 안의 키

| 키                | 의미                                        |
| ---------------- | ----------------------------------------- |
| `title`          | 제목                                        |
| `url`            | 링크                                        |
| `content`        | 본문 발췌                                     |
| `score`          | 검색어와의 관련도 (0~1, 높을수록 관련 있음)               |
| `published_date` | 발행일 (`topic="news"`일 때 제공)                |
| `raw_content`    | 전체 본문. `include_raw_content=True`일 때만 채워짐 |
| `id`             | 결과 식별자                                    |

## 값 꺼내 쓰기

```python
for r in news["results"]:
    print(r["title"])
    print(r["url"])
    print(r["published_date"])
    print(r["score"])
```

## 참고
- `topic="news"`라도 **뉴스 기사만 나오지는 않습니다.** 이번에도 세 번째 결과는 유튜브 영상이었습니다. 특정 언론사만 원하면 `include_domains`를 쓰세요.
- 적어 주신 코드의 `max_results=3,,`는 쉼표가 두 개라서 그대로 실행하면 `SyntaxError`가 납니다. `max_results=3,`로 고치면 됩니다.

---

`result.content`는 **해당 페이지 본문 중에서 Tavily가 검색어와 관련 있다고 판단해 뽑아 준 발췌문**입니다. 페이지 전체가 아닙니다.

## 실제 예시
방금 검색 결과의 앞부분입니다 (제가 200자에서 잘라 출력했고, 실제 값은 더 길 수 있습니다).

**뉴스 기사**
```
Investing.com - Google이 Gemini를 대화형 AI에서 한 단계 확장해, 사용자의 개입을 줄이면서
앱과 웹사이트, 각종 서비스에서 일상 업무를 처리하는 새로운 에이전트를 선보였다. ...
```

**유튜브 영상**
```
# [Session 2] Want to Work Smarter? Build Your Own AI Agent
## Transcript
어, 에이전트는 AI와 다르게 하나의 잘 만들어진 에이전트를 다른 사용자와 ...
```

## 특징
- 기사나 블로그는 **본문 문단**, 유튜브는 **자막**처럼 페이지 종류에 따라 내용이 달라집니다.
- `#`, `##` 같은 **마크다운 기호**가 섞일 수 있습니다.
- 메뉴 이름, 광고 문구, 말버릇("어, 이제") 같은 **불필요한 텍스트**가 들어갈 수 있습니다.
- 원문에서 뽑은 텍스트라서 **언어는 대체로 원문 그대로**입니다.

## 비슷한 필드와 비교

| 필드 | 내용 | 길이 | 받는 방법 |
|---|---|---|---|
| `results[i]["content"]` | 검색어 관련 **발췌문** | 짧음~중간 | 기본 제공 |
| `results[i]["raw_content"]` | 페이지 **전체 본문** | 긺 | `include_raw_content=True` |
| `answer` | 여러 결과를 종합해 Tavily가 **새로 쓴 답변** | 짧음~중간 | `include_answer=True` |

## 언제 무엇을 쓰나
- **검색 결과 목록을 보여 줄 때**: `title` + `url` + `content`
- **LLM에 근거 자료로 넘길 때**: 보통 `content`로 충분
- **문서 전체를 분석하거나 RAG에 저장할 때**: `raw_content`
- **바로 답 한 단락이 필요할 때**: `answer`

`content`는 일부만 뽑은 것이라 앞뒤 맥락이 빠질 수 있습니다. 수치나 인용처럼 정확해야 하는 내용은 `raw_content`나 `url`의 원문으로 확인하세요.


---


가장 큰 차이는 **URL을 누가 정하느냐**입니다.
- `raw_content`: **Tavily가 검색해서 찾은 페이지**의 본문을 함께 받습니다.
- Extract API: **내가 지정한 URL**의 본문을 받습니다. 검색은 하지 않습니다.

## 비교

| | `include_raw_content=True` | Extract API |
|---|---|---|
| 메서드 | `client.search()` | `client.extract()` |
| 입력 | 검색어 | URL (한 번에 최대 20개) |
| 검색 수행 | O | X |
| 본문 위치 | `results[i]["raw_content"]` | `results[i]["raw_content"]` |
| `score`, `content` 발췌 | 있음 | 기본적으로 없음 |
| 추출 깊이 조절 | 별도 옵션 없음 | `extract_depth="basic"` / `"advanced"` |
| 실패 처리 | `raw_content`가 `None`일 수 있음 | `failed_results`에 따로 담김 |
| 크레딧 | 검색 비용 (basic 1, advanced 2) | 성공한 URL 5개당 basic 1, advanced 2 |

## 코드 비교

**검색 + 본문**
```python
res = client.search(
    query="AI 에이전트 최신 동향",
    max_results=3,
    include_raw_content=True,  # 또는 "markdown", "text"
)

for r in res["results"]:
    print(r["url"], (r["raw_content"] or "")[:300])
```

**Extract**
```python
res = client.extract(
    urls=["https://kr.investing.com/news/stock-market-news/article-2209435"],
    extract_depth="basic",
    format="markdown",
)

for r in res["results"]:
    print(r["url"], r["raw_content"][:300])

for f in res["failed_results"]:
    print("실패:", f["url"], f["error"])
```

## 언제 무엇을 쓰나

| 상황 | 선택 |
|---|---|
| 어떤 페이지를 볼지 모른다 | `search` + `include_raw_content` |
| 읽을 URL을 이미 알고 있다 | `extract` |
| 검색 결과 10개 중 2~3개만 전문이 필요하다 | `search`로 찾고, 고른 URL만 `extract` |
| 표가 많거나 본문이 잘 안 뽑힌다 | `extract` + `extract_depth="advanced"` |

## 에이전트에서 자주 쓰는 조합
1. `search()`로 `content`만 받아 후보를 찾습니다.
2. `score`나 LLM 판단으로 읽을 URL을 고릅니다.
3. 고른 URL만 `extract()`로 전문을 가져옵니다.

처음부터 `include_raw_content=True`로 받으면 안 읽을 페이지의 전문까지 따라와서 LLM 토큰이 크게 늘어납니다.

두 방식 모두 로그인이나 유료 구독이 필요한 페이지는 못 가져올 수 있고, `raw_content`에 메뉴나 광고 문구가 섞일 수 있습니다. 크레딧 기준은 바뀔 수 있으니 Tavily 요금 문서에서 확인하세요.


---


`search`와 `extract` 외에 `map`, `crawl`, `research`, `qna_search`, `get_search_context`가 유용합니다. 설치된 `tavily-python`에 모두 있습니다.

## 한눈에 보기

| 함수 | 하는 일 | 입력 | 반환 | 용도 |
|---|---|---|---|---|
| `map` | 사이트 안의 **URL 목록** 수집 | 시작 URL | dict (URL 리스트) | 사이트 구조 파악 |
| `crawl` | 사이트를 돌며 **URL + 본문** 수집 | 시작 URL | dict (페이지별 본문) | 문서 사이트 RAG 구축 |
| `research` | 여러 번 검색해 **리서치 보고서** 작성 | 주제 | dict (비동기 작업) | 시장 조사, 기술 조사 |
| `get_research` | `research` **결과 조회** | `request_id` | dict (상태, 보고서) | `research`와 짝 |
| `qna_search` | 검색 후 **답변만** 반환 | 질문 | str | 간단한 Q&A |
| `get_search_context` | 검색 결과를 **LLM용 문자열**로 반환 | 검색어 | str | 프롬프트에 끼워 넣기 |

## 사용 예
`client`는 ex02.py와 같습니다.

### 1. `map`: URL 목록
```python
res = client.map(url="https://docs.tavily.com", max_depth=1, limit=10)

for url in res["results"]:
    print(url)
```

### 2. `crawl`: URL + 본문
```python
res = client.crawl(
    url="https://docs.tavily.com",
    max_depth=1,
    limit=5,
    instructions="Python SDK 관련 페이지만",
)

for page in res["results"]:
    print(page["url"], len(page["raw_content"] or ""))
```

### 3. `research` + `get_research`: 보고서
```python
import time

task = client.research(input="2026년 AI 에이전트 프레임워크 비교", model="mini")

while True:
    res = client.get_research(task["request_id"])
    if res["status"] in ("completed", "failed"):
        break
    time.sleep(5)

print(res.get("content"))
```

### 4. `qna_search`: 답변만
```python
answer = client.qna_search(query="LangGraph를 만든 회사는?")
print(answer)
```

### 5. `get_search_context`: LLM용 문자열
```python
context = client.get_search_context(query="AI 에이전트 최신 동향", max_tokens=2000)

prompt = f"다음 자료를 참고해 답해줘.\n\n{context}\n\n질문: AI 에이전트 동향은?"
```

## 상황별 선택

| 하고 싶은 것             | 함수                   |
| ------------------- | -------------------- |
| 관련 페이지 찾기           | `search`             |
| 아는 URL의 본문 읽기       | `extract`            |
| 사이트에 어떤 페이지가 있는지 보기 | `map`                |
| 사이트 여러 페이지를 통째로 읽기  | `crawl`              |
| 짧은 답 하나 받기          | `qna_search`         |
| 내 LLM에 검색 결과 넘기기    | `get_search_context` |
| 깊이 조사한 보고서 받기       | `research`           |

## 주의점
- **`crawl`과 `research`는 크레딧을 많이 씁니다.** 처음에는 `limit=5`, `model="mini"`처럼 작게 시작하세요.
- **`qna_search`는 `search_depth` 기본값이 `"advanced"`** 라서 기본 `search`보다 크레딧이 더 듭니다.
- 함수와 인자는 설치된 버전에서 확인했지만, 위 예제 코드를 실행해 보지는 않았습니다.

배우는 순서로는 `map` → `crawl` → `research`를 추천합니다. 원하시면 ex03.py로 만들어 드릴 수 있습니다.


---


**"ex06, ex07이 쓰는 함수는 곧 없어질 예정이니, 같은 일을 `search()`로 하도록 코드를 고치라"** 는 뜻입니다.

**deprecated**는 "지금은 동작하지만 더 이상 권장하지 않고, 나중 버전에서 삭제될 수 있다"는 표시입니다. 그래서 실행할 때 이런 경고가 떴습니다.

```
DeprecationWarning: qna_search is deprecated and will be removed in future versions.
```

두 함수는 사실 **내부에서 검색을 한 뒤 결과를 가공해 주는 함수**입니다. 그래서 `search()`로 똑같이 만들 수 있습니다.

## ex06: 답변만 받기

**지금 (없어질 예정)**
```python
answer = client.qna_search(query=query, max_results=3)
```

**바꾼 후**
```python
response = client.search(query=query, max_results=3, include_answer=True)
answer = response["answer"]
```

`search()`에 "요약 답변도 줘"(`include_answer=True`)라고 요청하고, 결과에서 `answer`만 꺼내는 것입니다.

## ex07: LLM에 넘길 문자열 만들기

**지금 (없어질 예정)**
```python
context = client.get_search_context(query=query, max_results=3, max_tokens=10000)
```

**바꾼 후**
```python
response = client.search(query=query, max_results=3)

context = "\n\n".join(
    f"출처: {r['url']}\n내용: {r['content']}" for r in response["results"]
)
```

`search()`로 결과를 받고, 각 결과의 `url`과 `content`를 이어 붙여 하나의 문자열로 만드는 것입니다. 이렇게 하면 한글이 `\uXXXX`로 변환되는 문제도 없습니다. 대신 `max_tokens` 같은 자동 길이 제한은 없어서, 필요하면 직접 잘라야 합니다.

## 정리

| 하고 싶은 것 | 예전 함수 | 새 방식 |
|---|---|---|
| 답변만 받기 | `qna_search()` | `search()` + `answer` 꺼내기 |
| LLM용 자료 만들기 | `get_search_context()` | `search()` + `url`, `content` 이어 붙이기 |

지금 당장 안 바꿔도 두 예제는 잘 돌아갑니다. 설명만 물어보신 것 같아서 파일은 수정하지 않았습니다.

ex06.py와 ex07.py를 위처럼 `search()`를 쓰도록 수정해 드릴까요?