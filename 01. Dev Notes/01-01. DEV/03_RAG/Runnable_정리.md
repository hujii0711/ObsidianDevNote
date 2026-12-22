이 체인에서 `RunnablePassthrough()`는 **체인을 호출할 때 넣은 값을 그대로 받아서 `n` 자리에 전달하는 역할**을 합니다.

### 동작 흐름

```python
chain.invoke(3)
```

이렇게 호출하면 체인 맨 앞의 딕셔너리가 실행됩니다. LangChain은 이 딕셔너리를 `RunnableParallel`로 바꿔서, **같은 입력값 `3`을 각 값(Runnable)에 동시에 넘깁니다.**

| 키 | Runnable | 입력 `3`을 받아서 | 결과 |
|---|---|---|---|
| `today` | `RunnableLambda(get_today)` | `get_today(3)` 실행. 입력은 쓰지 않고 오늘 날짜를 반환 | `"Dec-04"` 등 |
| `n` | `RunnablePassthrough()` | 아무것도 바꾸지 않고 그대로 통과 | `3` |

그래서 `prompt`에는 다음 값이 들어갑니다.

```python
{"today": "Dec-04", "n": 3}
```

결과적으로 프롬프트는 `"Dec-04 가 생일인 유명인 3 명을 나열하세요. ..."`가 됩니다.

### 왜 필요한가요?

`prompt`는 `today`와 `n`이라는 두 변수가 든 **딕셔너리**를 입력으로 받아야 합니다. 그런데 사용자는 `chain.invoke(3)`처럼 **숫자 하나만** 넘깁니다. 그래서 이 숫자 하나를 딕셔너리로 바꿔 줘야 합니다.

- `today`는 사용자 입력과 상관없이 함수로 값을 만듭니다.
- `n`은 사용자 입력을 **그대로** 써야 하므로 `RunnablePassthrough()`를 씁니다.

정리하면 `RunnablePassthrough()`는 "들어온 입력을 가공하지 않고 이 키의 값으로 써라"는 뜻입니다. `lambda x: x`와 같은 일을 합니다.

### 참고

`RunnableLambda(get_today)`도 입력값 `3`을 받기 때문에 `get_today`는 **인자를 하나 받도록** 정의해야 합니다.

```python
from datetime import datetime

def get_today(a):  # 입력을 받지만 사용하지 않음
    return datetime.today().strftime("%b-%d")
```

`def get_today():`처럼 인자 없이 정의하면 `TypeError`가 납니다.

---

`chain.invoke(3)`에 넣은 `3`이 **그대로 `RunnablePassthrough()`의 출력이 됩니다.** `RunnablePassthrough()`는 자기 앞에서 들어온 값을 바꾸지 않고 내보내는데, 이 체인에서는 맨 앞에 있으니 `invoke()`의 인자가 곧 그 값입니다.

### 흐름으로 보기

```
chain.invoke(3)
      │
      ▼  입력 3이 딕셔너리의 모든 값에 똑같이 전달됨
{
  "today": RunnableLambda(get_today)  ← 3을 받지만 무시하고 "Dec-04" 반환
  "n":     RunnablePassthrough()      ← 3을 받아서 3 그대로 반환
}
      │
      ▼
{"today": "Dec-04", "n": 3}  →  prompt  →  llm  →  StrOutputParser
```

### invoke 인자를 바꾸면 n도 바뀝니다

| 호출 | `n`에 들어가는 값 | 프롬프트 |
|---|---|---|
| `chain.invoke(3)` | `3` | "...유명인 3 명을..." |
| `chain.invoke(5)` | `5` | "...유명인 5 명을..." |
| `chain.invoke("세")` | `"세"` | "...유명인 세 명을..." |
| `chain.invoke({"n": 3})` | `{"n": 3}` | "...유명인 {'n': 3} 명을..." ← 의도와 다름 |

마지막 줄을 보면, `RunnablePassthrough()`는 입력을 "이해"하지 않고 **통째로** 넘긴다는 점을 알 수 있습니다. 딕셔너리를 넣으면 `n`에 딕셔너리가 통째로 들어갑니다.

### 딕셔너리로 호출하고 싶다면

`invoke({"n": 3})`처럼 쓰고 싶으면 `n`만 꺼내도록 바꾸면 됩니다.

```python
from operator import itemgetter

chain = (
    {"today": RunnableLambda(get_today), "n": itemgetter("n")}
    | prompt | llm | StrOutputParser()
)
chain.invoke({"n": 3})
```

또는 `RunnablePassthrough.assign()`을 써서 들어온 딕셔너리는 그대로 두고 `today` 키만 추가할 수도 있습니다.

```python
chain = (
    RunnablePassthrough.assign(today=RunnableLambda(get_today))
    | prompt | llm | StrOutputParser()
)
chain.invoke({"n": 3})   # → {"n": 3, "today": "Dec-04"}
```

이 경우에도 `get_today`는 입력 딕셔너리 `{"n": 3}`을 인자로 받으므로 매개변수를 하나 두어야 합니다.

**한 줄 요약:** `invoke()`에 넣은 값이 체인의 입력이 되고, `RunnablePassthrough()`는 그 입력을 손대지 않고 `n`으로 넘깁니다.

---

네, 그렇게는 넣을 수 없습니다. `invoke()`는 **입력을 하나만** 받습니다.

```python
chain.invoke(input, config=None, **kwargs)
```

두 번째 위치 인자는 실행 설정용 `config` 자리입니다. 그래서 `chain.invoke(1, 2)`라고 쓰면 `2`가 `config`로 들어가고, 딕셔너리가 아니어서 에러가 납니다. 값을 두 개 넘기고 싶다면 **하나로 묶어서** 넣어야 합니다.

### 방법 1: 딕셔너리로 묶기 (가장 일반적)

```python
from operator import itemgetter

prompt = PromptTemplate.from_template(
    "{today} 가 생일인 유명인 {n} 명을 나열하세요. 나이가 {m}살 이상인 사람만."
)

chain = (
    {
        "today": RunnableLambda(get_today),
        "n": itemgetter("n"),
        "m": itemgetter("m"),
    }
    | prompt | llm | StrOutputParser()
)

chain.invoke({"n": 1, "m": 2})
```

여기서 `RunnablePassthrough()`를 쓰면 `n`에 `{"n": 1, "m": 2}` 딕셔너리가 통째로 들어갑니다. 그래서 값을 하나씩 꺼내는 `itemgetter`를 씁니다.

### 방법 2: 리스트나 튜플로 묶기

```python
chain = (
    {
        "today": RunnableLambda(get_today),
        "n": RunnableLambda(lambda x: x[0]),
        "m": RunnableLambda(lambda x: x[1]),
    }
    | prompt | llm | StrOutputParser()
)

chain.invoke([1, 2])
```

이 방법도 동작하지만, 키 이름이 보이는 딕셔너리 방식이 읽기 쉬워서 보통 방법 1을 씁니다.

### 혹시 "1명, 2명으로 두 번 실행"하려는 거라면

이 경우에는 `batch()`를 쓰면 됩니다.

```python
chain.batch([1, 2])
# → [1명 결과, 2명 결과]
```

`batch()`는 리스트의 각 값으로 `invoke()`를 따로 실행해서 결과를 리스트로 돌려줍니다. 기존 체인(`"n": RunnablePassthrough()`)을 고치지 않고 그대로 쓸 수 있습니다.
