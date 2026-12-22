`lib`은 한마디로 **화면이 없는 공용 코드**입니다. [CLAUDE.md:82](CLAUDE.md#L82)에도 "여러 feature·서버·목이 함께 쓰는 것"으로 정의되어 있습니다.

## 공통 특성

1. **UI가 없습니다.** `.tsx` 파일, React import, `"use client"`/`"use server"` 지시어가 하나도 없습니다.
2. **의존 방향이 한쪽입니다.** `app → features → components·lib` 규칙대로, `lib`에서 `features`, `components`, `app`을 import하는 곳은 없습니다.
3. **외부 의존성이 적습니다.** `next-auth`, `next/server`, `cn`, Node 내장 모듈뿐입니다.
4. **대부분 화면 없이 테스트할 수 있습니다.** `e2e/server/*.node.spec.ts`가 `pipeline`, `image-edit`, `format`, `server/*` 등을 브라우저 없이 직접 import합니다.

## 성격별 분류

| 성격 | 모듈 | 실행 위치 | 특징 |
|---|---|---|---|
| **순수 함수·규칙** | `pipeline`, `image-edit`, `format`, `breadcrumb`, `stream/` | 양쪽 | 네트워크나 저장소를 건드리지 않고 계산만 함 |
| **타입** | `types/` | 컴파일 시 | 요청·응답과 도메인 타입 |
| **API 클라이언트** | `api/` | 브라우저 | `fetch`·SSE 통신을 `ShortsApi` 인터페이스 뒤에 숨김 |
| **가짜 백엔드** | `mocks/` | 브라우저 | 메모리와 `localStorage`에 저장, 지연과 실패도 흉내 냄 |
| **서버 전용** | `server/` | Node | CLI 프로세스 실행, 파일 응답, 작업 관리 |
| **인증** | `auth`, `auth-secret` | 서버 | Auth.js 설정, 환경 변수로 로그인 방식 결정 |
| **재수출** | `utils` | 양쪽 | `cn` 한 줄 |

## 눈에 띄는 설계

- **인터페이스로 구현 교체**: `httpApi`와 `mockApi`가 같은 [ShortsApi](src/lib/api/contract.ts#L17)를 구현하므로, 화면은 어느 쪽인지 몰라도 됩니다.
- **불변 갱신**: [reduceStream](src/lib/stream/reduce.ts#L91)과 [markDownstreamStale](src/lib/pipeline.ts#L123)은 원본을 고치지 않고 새 객체를 반환합니다. React 상태에 바로 쓰기 좋은 형태입니다.
- **"막는 이유"를 반환**: [runBlockReason](src/lib/pipeline.ts#L70)은 `true/false` 대신 안내 문구나 `null`을 반환해, 판정과 안내를 한 번에 처리합니다.
- **오류 타입 통일**: 서버는 `CliError`를 [jsonError](src/lib/server/http.ts#L10)로 `{ message, code }` 응답으로 바꾸고, 클라이언트 쪽에는 `ApiError`가 있습니다.

## 주의할 점

- **`server/`는 route handler에서만 import해야 합니다.** 테스트가 직접 import하기 때문에 `server-only` 패키지를 일부러 쓰지 않았고, 이 규칙은 [CLAUDE.md:114](CLAUDE.md#L114)에 적혀 있습니다. 클라이언트에서 잘못 import해도 그 패키지가 막아 주지는 않습니다.
- **작업 목록은 서버 메모리에만 있습니다.** [jobs.ts:58](src/lib/server/jobs.ts#L58)이 `globalThis`에 보관하므로 개발 중 모듈 리로드에는 유지됩니다. 하지만 서버를 재시작하면 사라지고, 서버를 여러 대 띄우면 공유되지 않습니다.
- **일부 규칙은 Python과 맞춰야 합니다.** 예를 들어 [scenesNeedingImage](src/lib/pipeline.ts#L139)는 Python의 `needs_image`가 기준이라, 한쪽을 바꾸면 다른 쪽도 확인해야 합니다.

## 새 코드를 둘 곳
한 기능에서만 쓰면 `src/features/<이름>/`에 두고, **두 개 이상의 feature가 쓰게 되면** 화면 없는 코드는 `lib/`로, 공용 컴포넌트는 `components/common/`으로 올립니다([CLAUDE.md:107](CLAUDE.md#L107)).

---

**`.tsx`면 화면, `.ts`면 화면 없음**으로 거의 나뉩니다. `src`에는 `.tsx`가 78개, `.ts`가 68개 있고, 예외는 아래에 따로 적었습니다.

## 디렉터리별 구분

| 디렉터리 | `.tsx` | `.ts` | 구분 |
|---|---:|---:|---|
| [src/app/](src/app/) (`api` 제외) | 10 | 0 | 화면 |
| [src/app/api/](src/app/api/) | 0 | 10 | **화면 없음** (HTTP 응답) |
| [src/components/](src/components/) | 37 | 0 | 화면 |
| [src/features/](src/features/) | 30 | 16 | **섞여 있음** |
| [src/cmn/](src/cmn/) | 1 | 1 | 화면 없음 (provider, 훅) |
| [src/lib/](src/lib/) | 0 | 40 | 화면 없음 |
| [src/proxy.ts](src/proxy.ts) | 0 | 1 | 화면 없음 (로그인 차단) |

`src` 밖의 [e2e/](e2e/)(테스트), [docs/](docs/)(문서), [public/](public/)(정적 이미지)에도 화면 코드는 없습니다.

## 화면이 있는 소스

**1. 주소가 있는 화면** (`page.tsx` 6개)

| 주소 | 파일 |
|---|---|
| `/` | [(main)/page.tsx](src/app/(main)/page.tsx) |
| `/projects/new` | [projects/new/page.tsx](src/app/(main)/projects/new/page.tsx) |
| `/projects/[id]/[step]` | [[step]/page.tsx](src/app/(main)/projects/[id]/[step]/page.tsx) |
| `/settings` | [settings/page.tsx](src/app/(main)/settings/page.tsx) |
| `/mockup/image-editor` | [image-editor/page.tsx](src/app/(main)/mockup/image-editor/page.tsx) |
| `/login` | [login/page.tsx](src/app/login/page.tsx) |

`layout.tsx` 3개는 공통 틀이고, [step-screen.tsx](src/app/(main)/projects/[id]/[step]/_components/step-screen.tsx)는 단계에 맞는 화면을 고릅니다.

**2. 화면을 이루는 부품** (자체 주소 없음)
- `features/*/components/`: 기능별 화면
- `components/layout/`: 사이드바, 경로 표시줄 등 앱 틀
- `components/common/`: 이 앱 전용 공용 부품
- `components/shadcn-ui/`: shadcn 기본 부품 (고치지 않음)

## 화면이 없는 소스

| 역할 | 위치 |
|---|---|
| API 라우트 | `app/api/**/route.ts` |
| 서버 액션 | [auth-actions.ts](src/features/auth/actions/auth-actions.ts) |
| React 훅 | `features/images/hooks/`, `cmn/hooks/` |
| 순수 함수 | `features/projects/utils/`, `features/settings/utils/` |
| 목업 데이터 | `features/images/mocks/` |
| 공개 창구 | `features/*/index.ts` (재수출만) |
| 공용 로직, 타입, 서버 코드 | `lib/` |

## 확장자만으로 헷갈리는 파일

- [theme-provider.tsx](src/cmn/providers/theme-provider.tsx), [project-provider.tsx](src/features/pipeline/components/project-provider.tsx): `.tsx`지만 주 역할은 하위 화면에 테마나 프로젝트 상태를 전달하는 것입니다.
- [stream-meta.ts](src/features/pipeline/components/stream/stream-meta.ts): `components/` 안에 있지만 상태별 문구, 아이콘, 색을 모은 표시용 데이터입니다.
- `hooks/`의 훅: 화면을 그리지는 않지만 React와 브라우저가 필요합니다. `lib`의 순수 함수와는 성격이 다릅니다.

`"use client"`는 화면 유무와 관계없이 클라이언트 경계를 표시합니다. 예를 들어 `page.tsx` 6개는 모두 화면이지만 `"use client"`가 없는 서버 컴포넌트입니다.

`features/auth`의 `api`, `hooks`, `schemas`, `types`와 `cmn`의 `constants`, `stores`, `types`, `utils`는 `.gitkeep`만 있는 빈 폴더라 분류에서 뺐습니다.
