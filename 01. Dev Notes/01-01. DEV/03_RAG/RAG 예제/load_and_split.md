
LangChain에서 RAG를 구현할 때 사용하는

```python
split_docs = loader.load_and_split(text_splitter=text_splitter)
```

는 **문서를 로드하고, 로드한 문서를 지정한 분할 기준에 따라 작은 문서 조각(Chunk)으로 나누는 작업을 한 번에 수행하는 메서드**입니다.

## **1. 전체 동작 구조**

**원본 문서**
PDF, TXT, DOCX 등
⬇️
**loader.load()**
문서 내용 로드 → Document 객체 생성
⬇️
**text****_****splitter**
Chunk 크기 및 중첩(Overlap) 기준 적용
⬇️
**split****_****docs**
분할된 Document 객체 리스트
⬇️
**Embedding → Vector DB 저장**

## **2. 코드 구성 요소**

### **① loader**

문서를 읽어오는 역할입니다.
예를 들어 PDF 파일을 읽는 경우입니다.
```python
from langchain_community.document_loaders import PyMuPDFLoader

loader = PyMuPDFLoader("document.pdf")
```

`loader`는 PDF 파일을 읽고 LangChain의 `Document` 객체로 변환합니다.
Document 객체는 크게 두 가지 속성을 가집니다.
```python
Document(
    page_content="문서의 실제 텍스트 내용",
    metadata={
        "source": "document.pdf",
        "page": 0
    }
)
```

- `page_content`: 실제 문서 내용
- `metadata`: 출처, 페이지 번호 등의 부가 정보

### **② text_splitter**

문서를 어떤 기준으로 나눌지 결정합니다.
예를 들어 다음과 같이 설정할 수 있습니다.
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
```

| 옵션                 | 설명                   |
| ------------------ | -------------------- |
| `chunk_size=500`   | Chunk 최대 크기          |
| `chunk_overlap=50` | 인접 Chunk 사이에 중복시킬 크기 |

예를 들어 다음과 같이 분할됩니다.

**원본 문서**
A B C D E F G H I J K L M N O P Q R S T ...

**Chunk 분할 예시**
	Chunk 1
	A B C D E F G H I J
	
	Chunk 2
	중복 영역: G H I J

G H I J K L M N O P

이해를 위한 단순화된 예시이며 실제 분할은 문자 길이와 구분자에 따라 달라집니다.

### **③ load_and_split()**

이제 두 작업을 하나로 결합합니다.
```python
split_docs = loader.load_and_split(
    text_splitter=text_splitter
)
```

내부적으로는 다음과 유사한 작업을 수행합니다.
```python
docs = loader.load()
split_docs = text_splitter.split_documents(docs)
```

즉, 다음 두 코드는 기본적으로 같은 목적의 작업입니다.
```python
# 방법 1: 한 번에 처리
split_docs = loader.load_and_split(
    text_splitter=text_splitter
)

# 방법 2: 단계별 처리
docs = loader.load()
split_docs = text_splitter.split_documents(docs)
```

## **3. load_and_split()과 split_documents() 차이**

| 구분    | load_and_split() | split_documents() |
| ----- | ---------------- | ----------------- |
| 문서 로드 | 수행               | 수행하지 않음           |
| 문서 분할 | 수행               | 수행                |
| 입력값   | Text Splitter    | Document 리스트      |
| 반환값   | Document 리스트     | Document 리스트      |

특히 `split_documents()`는 이미 로드된 문서를 대상으로 하기 때문에 다양한 문서 처리 로직을 중간에 추가할 수 있습니다.

## **4. RAG 구현에서 추천하는 방식**

RAG를 학습하거나 실제 프로젝트에서 구현한다면 단계별 방식을 추천합니다.

```python
# 1. 문서 로드
docs = loader.load()

# 2. 문서 분할
split_docs = text_splitter.split_documents(docs)

# 3. 분할 결과 확인
print(f"원본 문서 수: {len(docs)}")
print(f"분할 문서 수: {len(split_docs)}")

# 4. Chunk 내용 확인
for i, doc in enumerate(split_docs[:3]):
    print(f"Chunk {i + 1}")
    print(doc.page_content)
    print(doc.metadata)

# 5. Vector DB 저장
vectorstore.add_documents(split_docs)
```

**단계별 처리를 추천하는 이유**

1. 원본 문서가 정상적으로 로드되었는지 확인할 수 있습니다.
2. Chunk 개수와 크기를 검증할 수 있습니다.
3. 메타데이터를 추가하거나 수정할 수 있습니다.
4. 불필요한 문서를 필터링할 수 있습니다.
5. Embedding 및 Vector DB 저장 전에 전처리할 수 있습니다.

참고로 `load_and_split()`은 편리한 메서드이지만 LangChain에서 deprecated 방향으로 안내되는 API이므로, 신규 프로젝트에서는 `load()`와 `split_documents()`를 분리해서 사용하는 편이 좋습니다.

**핵심 정리:** `load_and_split()`은 문서 로드와 Chunk 분할을 결합한 편의 메서드이며, RAG에서는 분할된 `Document` 리스트를 Embedding 모델에 전달하여 벡터화하는 것이 다음 단계입니다.

---

`RecursiveCharacterTextSplitter`**는** `loader.load_and_split()`**의** `text_splitter` **인자로 사용할 수 있습니다.**

대표적으로 다음과 같이 사용합니다.
```python
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. PDF Loader
loader = PyMuPDFLoader("document.pdf")

# 2. Text Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

# 3. 문서 로드 및 분할
split_docs = loader.load_and_split(
    text_splitter=text_splitter
)

print(f"분할된 문서 수: {len(split_docs)}")
```

### **동작 구조**
```
PyMuPDFLoader
      |
      v
load_and_split()
      |
      +-- loader.load()
      |       |
      |       v
      |   Document 객체 생성
      |
      +-- RecursiveCharacterTextSplitter
              |
              v
          Chunk 분할
              |
              v
          split_docs
```

### **RecursiveCharacterTextSplitter의 특징**

일반적인 `CharacterTextSplitter`와 달리 여러 구분자를 우선순위에 따라 적용합니다.

|순서|구분자|분할 기준|
|---|---|---|
|1|`\n\n`|문단|
|2|`\n`|줄바꿈|
|3|공백|단어|
|4|`""`|문자|

큰 단위부터 분할을 시도하고, Chunk 크기를 초과하면 다음 구분자를 사용합니다.

**결론:** `load_and_split()`은 특정 Splitter에 종속되지 않습니다. `TextSplitter` 인터페이스를 구현한 객체라면 `RecursiveCharacterTextSplitter`를 포함해 사용할 수 있습니다.