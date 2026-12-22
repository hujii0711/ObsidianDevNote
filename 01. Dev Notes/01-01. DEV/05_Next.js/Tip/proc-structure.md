# shorts_maker_proc 최종 디렉터리 구조

새 단계를 쉽게 추가하기 위한 목표 구조다. 아직 구현하지 않았다.
자세한 설계와 작업 순서는 [설계 문서](superpowers/specs/2026-12-02-proc-step-structure-design.md)에 있다.

## 구조

`[신규]`는 새로 만드는 것, `[이동]`은 다른 폴더에서 옮겨 오는 것이다. `__init__.py`는 생략했다.

```
shorts_maker_proc/
├─ pyproject.toml  uv.lock  .python-version  .env
├─ README.md  CLAUDE.md
├─ outputs/                # 실행 결과. 프론트가 직접 읽으므로 위치 고정
├─ tests/                  # 패키지와 같은 폴더 구조
└─ src/shorts_maker_proc/
   ├─ __main__.py          # 실행 시작점
   │
   ├─ cli/                 # 명령 처리, 실행 잠금, 의존성 조립
   │  ├─ main.py
   │  ├─ default_deps.py   # [이동] 실제 외부 의존성 연결(기존 wiring.py)
   │  └─ lock.py
   │
   ├─ engine/              # [신규] 모든 단계가 함께 쓰는 실행 장치
   │  ├─ runner.py         # [이동] step run 실행기, StepRunner
   │  ├─ save.py           # [이동] step save 처리
   │  ├─ registry.py       # [이동] 단계 등록과 등록 검사
   │  ├─ events.py         # [이동] 그래프 진행을 화면 이벤트로 변환
   │  └─ instrument.py     # [이동] 도구 호출 알림
   │
   ├─ steps/               # 개별 단계: 파일 하나가 단계 하나
   │  ├─ research.py       # 검색
   │  ├─ script.py         # 대본 작성
   │  ├─ scenes.py         # 장면 생성 및 분할
   │  ├─ images.py         # 이미지 편집
   │  ├─ render.py         # 영상 합성
   │  ├─ guards.py         # 공용 가드레일과 근거 기사 읽기
   │  └─ checks.py         # [신규] 공용 결과 검증 함수
   │
   ├─ project/             # 프로젝트 저장과 단계 공통 규칙
   │  ├─ specs.py          # [신규] 단계 표(id, 순서, 라벨, 편집·가드 여부)
   │  ├─ model.py          # project.json 모양
   │  ├─ rules.py          # 단계 순서와 상태 규칙
   │  └─ store.py          # project.json 읽기·쓰기·잠금
   │
   ├─ research/            # 뉴스 검색, 본문 추출·정리
   │  └─ nodes.py  search.py  article.py  guards.py
   ├─ script/              # 대본 작성, 대본 가드레일
   │  └─ nodes.py  text.py  guards.py  sources.py
   ├─ scenes/              # 장면 분할, 장면 설명
   │  └─ nodes.py  main.py
   ├─ media/               # 음성, 이미지, 자막, 영상 합성
   │  └─ nodes.py  tts.py  visuals.py  pixabay.py  images.py
   │     edit.py  subtitles.py  render.py
   ├─ memory/              # 사용자 선호, 이미 쓴 기사
   │  └─ nodes.py  store.py
   │
   ├─ core/                # 모든 폴더가 쓰는 바탕
   │  ├─ state.py  deps.py  paths.py  progress.py  cancel.py  llm.py
   │  ├─ text.py           # [신규] count_chars
   │  └─ prefs.py          # [신규] DEFAULT_PREFS
   │
   └─ translation/         # 실험용 단독 번역 모듈
```

`project/validate.py`는 없앤다. 단계별 검증은 각 단계 파일로, 공용 검증 함수는 `steps/checks.py`로 옮긴다.

## import 방향

```
cli → engine, steps → 기능 폴더, project → core
```

- 기능 폴더(`research`, `script`, `scenes`, `media`, `memory`)와 `project`는 `core`만 import한다.
- `steps`는 `engine`을 쓸 수 있다(`registry`와 `save` 제외). 반대로 `engine`에서는 `registry.py`만 `steps`를 import한다.
- 단계 파일끼리는 import하지 않는다.
- `cli`는 모든 폴더를 import할 수 있다. `cli/default_deps.py`는 `core`와 기능 폴더만 쓴다.

## 새 코드를 둘 곳

| 추가할 것 | 위치 |
|---|---|
| 새 단계 | `project/specs.py` 한 줄, `steps/<단계>.py`, `engine/registry.py` 등록 한 줄 |
| 새 단계의 로직 | 새 기능 폴더(`nodes.py`와 로직 파일) |
| 기존 단계 개선 | 해당 기능 폴더 |
| 새 외부 호출 | 기능 폴더, `core/deps.py`, `cli/default_deps.py` |
| 여러 단계가 쓰는 검사 | `steps/guards.py` 또는 `steps/checks.py` |

새 단계는 프론트(`shorts_maker_web`)의 단계 정의와 화면도 함께 고쳐야 한다.

## 필요할 때 나눌 것

| 변경 | 시점 |
|---|---|
| 외부 호출을 `providers/`로 분리 | 새 단계가 새 외부 서비스를 쓸 때 |
| `steps/<단계>.py`를 폴더로 전환 | 파일이 약 400줄을 넘을 때 |
| `cli/main.py` 분리 | 새 명령 그룹이 생길 때 |
