
Next.js에서 Tailwind CSS를 쓰는 흐름을 **설치 → 연결 → 클래스로 스타일링 → 디자인 토큰 관리** 순서로 정리했습니다. 현재 기준인 **Tailwind v4**이고, 명령어는 npm 기준입니다.

## 1. 설치

**새 프로젝트**: `create-next-app`에서 Tailwind를 선택하면 아래 설정이 자동으로 됩니다.

```bash
npx create-next-app@latest my-app
# "Would you like to use Tailwind CSS?" → Yes
```

**기존 프로젝트에 추가**

```bash
npm install tailwindcss @tailwindcss/postcss postcss
```

`postcss.config.mjs` 파일을 만듭니다.

```js
export default {
  plugins: { "@tailwindcss/postcss": {} },
}
```

v4부터는 `tailwind.config.js`가 필요 없습니다. 설정은 CSS 파일 안에서 합니다.

## 2. 전역 CSS 연결

`app/globals.css`

```css
@import "tailwindcss";
```

`app/layout.tsx`

```tsx
import "./globals.css"

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ko">
      <body className="bg-white text-gray-900 antialiased">{children}</body>
    </html>
  )
}
```

여기까지 하면 모든 페이지와 컴포넌트에서 Tailwind 클래스를 쓸 수 있습니다.

## 3. 클래스로 스타일 입히기

CSS 파일을 따로 만들지 않고 `className`에 유틸리티 클래스를 나열합니다.

```tsx
<div className="mx-auto max-w-4xl p-6">
  <h1 className="mb-4 text-2xl font-bold">대시보드</h1>
  <div className="rounded-lg border bg-white p-4 shadow-sm">
    <p className="text-sm text-gray-500">오늘 거래 건수</p>
    <p className="text-3xl font-semibold">1,284</p>
  </div>
</div>
```

|분류|예시|의미|
|---|---|---|
|여백|`p-4`, `px-6`, `mt-2`, `gap-4`|padding, margin, 간격 (1 = 0.25rem = 4px)|
|크기|`w-full`, `h-10`, `max-w-4xl`, `size-8`|너비, 높이|
|레이아웃|`flex`, `grid`, `grid-cols-4`, `items-center`, `justify-between`|배치|
|글자|`text-sm`, `text-2xl`, `font-bold`, `text-gray-500`|크기, 굵기, 색|
|배경·테두리|`bg-white`, `border`, `rounded-lg`, `shadow-sm`|박스 꾸미기|

## 4. 상태·반응형·다크 모드

클래스 앞에 **접두사**를 붙여 조건을 겁니다.

```tsx
<button className="
  rounded-md bg-blue-600 px-4 py-2 text-white
  hover:bg-blue-700                  /* 마우스를 올렸을 때 */
  focus-visible:ring-2               /* 키보드 포커스 */
  disabled:opacity-50                /* 비활성 */
  dark:bg-blue-500                   /* 다크 모드 */
">
  저장
</button>

<div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
  {/* 모바일 1열 → 768px 이상 2열 → 1280px 이상 4열 */}
</div>
```

|접두사|조건|
|---|---|
|`hover:` `focus:` `active:` `disabled:`|상태|
|`sm:` `md:` `lg:` `xl:` `2xl:`|화면 너비 이상일 때 (모바일 우선)|
|`dark:`|다크 모드|
|`data-[state=open]:`|data 속성 값 (shadcn 컴포넌트에서 많이 씀)|
|`group-hover:`|부모 요소에 마우스를 올렸을 때|

## 5. 디자인 토큰: @theme

회사 색상, 폰트 같은 공통 값은 `globals.css`의 `@theme`에 정의합니다. 정의한 변수는 자동으로 클래스가 됩니다.

```css
@import "tailwindcss";

@theme {
  --color-brand: #0057b8;          /* → bg-brand, text-brand, border-brand */
  --color-brand-light: #e6f0fa;
  --font-sans: "Pretendard", sans-serif;   /* → 기본 글꼴 */
  --breakpoint-3xl: 1920px;        /* → 3xl: 접두사 */
}
```

```tsx
<button className="bg-brand text-white hover:bg-brand/90">확인</button>
```

`/90`은 투명도 90%라는 뜻입니다.

## 6. 반복되는 스타일 정리

같은 클래스 묶음이 여러 곳에 반복되면 아래 순서로 정리합니다.

**① 컴포넌트로 만들기** (가장 권장)

```tsx
function Card({ className, ...props }: React.ComponentProps<"div">) {
  return <div className={cn("rounded-lg border bg-white p-4 shadow-sm", className)} {...props} />
}
```

앞서 본 `cn`을 쓰면 사용하는 쪽에서 `className`으로 일부만 덮어쓸 수 있습니다. 변형이 많으면 `cva`를 씁니다.

**② CSS에 사용자 클래스 정의** (컴포넌트로 만들기 애매할 때)

```css
@utility card-box {
  @apply rounded-lg border bg-white p-4 shadow-sm;
}
```

## 7. shadcn/ui를 쓸 때

`npx shadcn@latest init`을 실행하면 `globals.css`에 다음 내용이 추가됩니다.

- `:root`와 `.dark`에 색상 변수 (`--background`, `--primary`, `--border` 등)
- `@theme inline`으로 이 변수를 `bg-background`, `text-primary` 같은 클래스에 연결

그러면 `bg-white`, `text-gray-900`처럼 색을 직접 쓰는 대신 **`bg-background`, `text-foreground`, `bg-primary`** 같은 의미 기반 클래스를 쓰게 됩니다. 이 방식이면 `globals.css`의 변수만 바꿔서 전체 테마를 바꿀 수 있고, 다크 모드도 자동으로 적용됩니다.

## 편의 도구

- **VS Code 확장 "Tailwind CSS IntelliSense"**: 클래스 자동 완성과, 마우스를 올리면 실제 CSS를 미리 보여 줍니다. 꼭 설치하세요.
- **prettier-plugin-tailwindcss**: 클래스 순서를 자동으로 정렬해 줍니다.

```bash
npm install -D prettier prettier-plugin-tailwindcss
```