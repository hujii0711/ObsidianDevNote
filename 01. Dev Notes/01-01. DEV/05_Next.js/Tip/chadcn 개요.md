
shadcn/ui는 조합 가능하고 접근성을 고려한 컴포넌트를 제공하는 사이트입니다. 코드를 직접 수정하고 확장할 수 있어, 자신만의 디자인 시스템과 컴포넌트 라이브러리를 만드는 기반으로 쓸 수 있습니다. 패키지로 설치하는 라이브러리가 아니라, 컴포넌트 코드를 내 프로젝트에 복사해 넣고 직접 고쳐 쓰는 방식입니다. Next.js, React, Tailwind CSS를 기반으로 하고, shadcn이 만들고 Vercel이 후원하며, 소스 코드는 GitHub에 공개되어 있습니다.

**상단 메뉴**
- **Docs**: 설치 방법, CLI 사용법, 테마 설정, 프레임워크별(Next.js, Vite 등) 설정 같은 사용 설명서입니다. 처음 쓴다면 여기서 시작하면 됩니다.
- **Components**: Button, Dialog, Table, Form 같은 개별 컴포넌트 목록입니다. 메뉴마다 미리보기, 설치 명령어, 사용 예제 코드가 있습니다.
- **Blocks**: 컴포넌트를 조합해 만든 완성형 UI 묶음입니다. 대시보드, 로그인 화면, 사이드바 레이아웃처럼 바로 복사해 쓸 수 있습니다.
- **Charts**: 차트 컴포넌트입니다. Area, Bar, Line, Pie 같은 유형별 예제가 있고, Recharts를 바탕으로 만들어졌습니다.
- **Directory**: 커뮤니티가 공개한 shadcn 호환 레지스트리(서드파티 컴포넌트 모음)를 찾아볼 수 있는 목록입니다.
- **Typeset**: 타이포그래피 관련 페이지입니다. 홈 화면에는 따로 설명이 없어서 정확한 내용은 들어가서 확인해 보셔야 합니다.
- **Create**: 스타일, 색상 테마, 폰트 같은 설정을 골라 새 프로젝트를 시작하는 생성 도구입니다.

상단 메뉴 외에도 문서 검색, 테마 전환, GitHub 링크(스타 수 표시), 새 기능 소식(변경 로그 링크)이 있습니다.

참고로 홈 화면에 보이는 사이드바(Overview, Planning, Support, Account)는 사이트 메뉴가 아닙니다. 컴포넌트로 이런 화면을 만들 수 있다는 걸 보여주는 대시보드 예시입니다.

처음 둘러보신다면 **Docs → Installation**에서 설치하고, **Components**에서 필요한 컴포넌트를 하나씩 추가하는 순서를 권합니다.

---
컴포넌트 수는 **66개**입니다. "All Components" 목록과 사이드바의 "Components" 섹션에 같은 컴포넌트 66개가 있고, "New" 표시가 붙은 Code Block과 Trace도 여기에 포함됩니다.

종류별로 나누면 다음과 같습니다.

- **입력/폼**: Button, Button Group, Checkbox, Combobox, Date Picker, Calendar, Field, Input, Input Group, Input OTP, Label, Native Select, Radio Group, Select, Slider, Switch, Textarea, Toggle, Toggle Group, Questionnaire
- **오버레이/메뉴**: Alert Dialog, Dialog, Drawer, Sheet, Popover, Hover Card, Tooltip, Context Menu, Dropdown Menu, Menubar, Command, Navigation Menu
- **레이아웃/내비게이션**: Accordion, Aspect Ratio, Breadcrumb, Card, Carousel, Collapsible, Direction, Item, Pagination, Resizable, Scroll Area, Separator, Sidebar, Tabs
- **데이터 표시**: Avatar, Badge, Chart, Data Table, Table, Kbd, Typography, Empty, Code Block, Marker
- **피드백/상태**: Alert, Progress, Skeleton, Spinner, Toast
- **채팅/AI UI 계열**: Attachment, Bubble, Message, Message Scroller, Trace

shadcn/ui는 컴포넌트를 자주 추가하므로, 나중에 보시면 개수가 달라져 있을 수 있습니다.


---

CLI 페이지에는 명령어가 모두 11개 있습니다. 실행은 `npx shadcn@latest <명령어>` 형태로 합니다. (pnpm은 `pnpm dlx`, bun은 `bunx`)

## 공통 옵션

대부분의 명령어에 공통으로 붙는 옵션입니다. 아래 명령어별 정리에서는 생략했습니다.

|옵션|설명|
|---|---|
|`-c, --cwd <cwd>`|작업 디렉터리 지정 (기본값: 현재 위치)|
|`-y, --yes`|확인 질문 생략|
|`-s, --silent`|출력 끄기|
|`-h, --help`|도움말|
|`--json`|결과를 JSON으로 출력 (preset, docs, info)|

## 명령어 요약

|명령어|용도|
|---|---|
|`init` (= `create`)|프로젝트 초기화 또는 새 프로젝트 생성|
|`add`|컴포넌트 추가|
|`apply`|기존 프로젝트에 프리셋(테마, 폰트) 적용|
|`preset`|프리셋 코드 확인, 조회|
|`view`|설치 전 레지스트리 항목 미리 보기|
|`search` (= `list`)|레지스트리 검색|
|`build`|자체 레지스트리용 JSON 생성|
|`docs`|컴포넌트 문서, API 레퍼런스 조회|
|`info`|프로젝트 정보 확인|
|`migrate`|마이그레이션 실행|
|`eject`|shadcn 의존성 제거 (되돌릴 수 없음)|

## 명령어별 상세

**1. init**: `shadcn init [options] [components...]`  
기존 프로젝트를 초기화하거나 `--name`으로 새 프로젝트를 만듭니다. 의존성 설치, `cn` 유틸 추가, CSS 변수 설정을 수행합니다.

|옵션|설명|
|---|---|
|`-t, --template`|next, vite, start, react-router, laravel, astro 중 선택|
|`-b, --base`|컴포넌트 기반 라이브러리 (base, radix, aria)|
|`-p, --preset`|프리셋 사용|
|`-d, --defaults`|기본 설정 사용 (template=next, preset=nova)|
|`-f, --force`|기존 설정 덮어쓰기|
|`-n, --name`|새 프로젝트 이름|
|`--css-variables`|CSS 변수 테마 사용 여부|
|`--monorepo`|모노레포 구성 여부|
|`--rtl`|RTL 지원 여부|
|`--pointer`|버튼에 포인터 커서 적용 여부|
|`--reinstall`|기존 UI 컴포넌트 재설치 여부|

`--css-variables`부터 `--reinstall`까지는 끌 때 `--no-` 형태(`--no-rtl` 등)로 씁니다.

**2. add**: `shadcn add [options] [components...]`  
컴포넌트와 의존성을 추가합니다. 실무에서 가장 많이 씁니다.

|옵션|설명|
|---|---|
|`-o, --overwrite`|기존 파일 덮어쓰기|
|`-a, --all`|모든 컴포넌트 추가|
|`-p, --path`|컴포넌트를 추가할 경로|
|`--dry-run`|파일을 쓰지 않고 변경 사항만 미리 보기|
|`--diff [path]`|기존 파일과의 차이 보기|
|`--view [path]`|파일 내용 보기|

**3. apply**: `shadcn apply [options] [preset]`  
기존 프로젝트에 프리셋을 적용합니다. `--only theme` 또는 `--only font`로 일부만 적용할 수 있습니다.

**4. preset**: 하위 명령 4개로 구성됩니다.

- `preset decode <code>`: 프리셋 코드 해석
- `preset resolve` (= `preset info`): 현재 프로젝트의 프리셋 조회
- `preset url <code>`: 프리셋 코드의 create URL 출력
- `preset open <code>`: 프리셋 코드를 브라우저에서 열기

**5. view**: `shadcn view [options] <items...>`  
설치하기 전에 레지스트리 항목의 내용을 확인합니다.

**6. search**: `shadcn search [options] <registries...>`

|옵션|설명|
|---|---|
|`-q, --query`|검색어|
|`-l, --limit`|레지스트리당 최대 표시 개수 (기본값 100)|
|`-o, --offset`|건너뛸 개수 (기본값 0)|

**7. build**: `shadcn build [options] [registry]`  
`registry.json`(기본값)을 읽어 레지스트리용 JSON을 만듭니다. `-o, --output`으로 저장 위치를 지정하며, 기본값은 `./public/r`입니다. 사내 컴포넌트 레지스트리를 만들 때 씁니다.

**8. docs**: `shadcn docs [options] [component]`  
컴포넌트 문서와 API를 터미널에서 조회합니다. `-b, --base`로 base, radix, aria 중 하나를 지정할 수 있고, 지정하지 않으면 프로젝트 설정을 따릅니다.

**9. info**: `shadcn info [options]`  
현재 프로젝트의 shadcn 설정 정보를 확인합니다.

**10. migrate**: `shadcn migrate [options] [migration] [path]`  
`-l`로 목록을 보고, `-f, --from`과 `-t, --to`로 변경 전후 값을 지정합니다.

|마이그레이션|내용|
|---|---|
|`cn`|`clsx`, `tailwind-merge`, `cnfast`를 `cn`으로 전환|
|`icons`|아이콘 라이브러리 변경 (lucide, tabler, hugeicons, phosphor, remixicon, radix)|
|`base-color`|테마 기본 색상 변경 (neutral, zinc, stone, mauve, olive, mist, taupe)|
|`rtl`|RTL 언어 지원용으로 컴포넌트 변환|
|`radix`|개별 `@radix-ui/react-*` 패키지를 통합 `radix-ui` 패키지로 변경|

**11. eject**: `shadcn eject [options]`  
`shadcn/tailwind.css`를 전역 CSS 파일에 인라인으로 넣고 `shadcn` 의존성을 제거합니다. 되돌릴 수 없으므로 실행 전에 확인이 필요합니다.

## 자주 쓰는 예시

```bash
npx shadcn@latest init -t next            # Next.js 프로젝트 초기화
npx shadcn@latest add button card table   # 컴포넌트 여러 개 추가
npx shadcn@latest add dialog --dry-run    # 설치 전 변경 사항 미리 보기
npx shadcn@latest add button --diff       # 수정한 컴포넌트와 최신 버전 비교
npx shadcn@latest migrate icons -f lucide -t tabler   # 아이콘 라이브러리 변경
```

`--dry-run`과 `--diff`가 특히 유용합니다. 컴포넌트를 직접 수정해서 쓰는 경우, 업데이트 전에 바뀌는 부분을 먼저 확인할 수 있습니다.

---
모든 명령어를 npm 환경(`npx`) 기준으로 다시 정리했습니다. 옵션 설명은 앞의 정리와 같고, 여기서는 실제 입력하는 명령어 위주로 묶었습니다.

## 실행 방식

|방식|명령|특징|
|---|---|---|
|설치 없이 실행 (권장)|`npx shadcn@latest <명령>`|항상 최신 버전으로 실행|
|프로젝트에 설치|`npm install -D shadcn` 후 `npx shadcn <명령>`|팀 전체가 같은 CLI 버전 사용|
|npm 스크립트로 등록|`package.json`에 `"ui": "shadcn"` 추가 후 `npm run ui -- add button`|명령을 짧게 쓸 수 있음|

`npx`로 처음 실행하면 패키지 설치 여부를 묻습니다. `npx -y shadcn@latest ...`처럼 `-y`를 붙이면 이 확인을 건너뜁니다. CI나 스크립트에서 유용합니다.

## 명령어별 npm 사용법

**1. init**: 프로젝트 초기화 또는 새 프로젝트 생성

```bash
npx shadcn@latest init                       # 기존 프로젝트 초기화 (대화형)
npx shadcn@latest init -t next -n my-app     # Next.js 새 프로젝트 생성
npx shadcn@latest init -d                    # 기본 설정으로 바로 초기화
npx shadcn@latest init -b radix --no-rtl     # Radix 기반, RTL 미사용
```

**2. add**: 컴포넌트 추가

```bash
npx shadcn@latest add button                 # 하나 추가
npx shadcn@latest add button card table      # 여러 개 추가
npx shadcn@latest add -a                     # 전체 추가
npx shadcn@latest add dialog -o              # 기존 파일 덮어쓰기
npx shadcn@latest add dialog --dry-run       # 변경 사항만 미리 보기
npx shadcn@latest add button --diff          # 기존 파일과 차이 비교
npx shadcn@latest add dashboard-01           # Block 추가
```

**3. apply**: 프리셋 적용

```bash
npx shadcn@latest apply <preset>
npx shadcn@latest apply <preset> --only theme    # 테마만 적용
```

**4. preset**: 프리셋 확인

```bash
npx shadcn@latest preset decode <code>       # 코드 해석
npx shadcn@latest preset info                # 현재 프로젝트 프리셋 조회
npx shadcn@latest preset url <code>          # create URL 출력
npx shadcn@latest preset open <code>         # 브라우저에서 열기
```

**5. view**: 설치 전 미리 보기

```bash
npx shadcn@latest view button
```

**6. search**: 레지스트리 검색

```bash
npx shadcn@latest search @shadcn -q button
npx shadcn@latest list @shadcn -l 20
```

**7. build**: 사내 레지스트리 JSON 생성

```bash
npx shadcn@latest build                      # ./registry.json → ./public/r
npx shadcn@latest build -o ./dist/r
```

**8. docs**: 컴포넌트 문서 조회

```bash
npx shadcn@latest docs button
npx shadcn@latest docs button --json
```

**9. info**: 프로젝트 정보 확인

```bash
npx shadcn@latest info
```

**10. migrate**: 마이그레이션

```bash
npx shadcn@latest migrate -l                             # 목록 보기
npx shadcn@latest migrate radix                          # 통합 radix-ui 패키지로 전환
npx shadcn@latest migrate icons -f lucide -t tabler      # 아이콘 라이브러리 변경
npx shadcn@latest migrate base-color -f neutral -t zinc  # 기본 색상 변경
```

**11. eject**: shadcn 의존성 제거 (되돌릴 수 없음)

```bash
npx shadcn@latest eject
```

## npm 사용 시 참고

- `add`를 실행하면 컴포넌트에 필요한 패키지(예: `@radix-ui/*`, `lucide-react`)가 **npm으로 자동 설치**되어 `package.json`에 추가됩니다. 따로 `npm install`을 하지 않아도 됩니다.
- 사내망처럼 외부 접근이 막힌 환경이라면 npm 레지스트리 접근(`npm config get registry`)과 `ui.shadcn.com` 접근이 둘 다 열려 있어야 합니다. 컴포넌트 코드를 `ui.shadcn.com`에서 받아오기 때문입니다.
- 버전을 고정해서 쓰려면 `npx shadcn@latest` 대신 `npx shadcn@<버전>`처럼 특정 버전을 지정합니다.