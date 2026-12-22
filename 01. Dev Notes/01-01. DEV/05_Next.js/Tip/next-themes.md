
next-themes는 **Next.js에서 다크 모드와 테마 전환을 처리하는 라이브러리**입니다. shadcn/ui의 Next.js용 다크 모드 가이드가 이 라이브러리를 사용합니다.

## 해결해 주는 문제

다크 모드를 직접 구현하면 다음 문제를 하나하나 처리해야 합니다. next-themes는 이것을 한 번에 해결해 줍니다.

|문제|next-themes의 처리|
|---|---|
|**새로고침할 때 화면 깜빡임**: 라이트 화면이 잠깐 보였다가 다크로 바뀜|페이지가 그려지기 전에 작은 스크립트로 테마를 먼저 적용|
|**선택한 테마 유지**|localStorage에 자동 저장|
|**OS 설정 따르기**: 윈도우·맥이 다크 모드면 자동으로 다크|`system` 테마 지원, OS 설정이 바뀌면 실시간 반영|
|**여러 탭 동기화**|한 탭에서 바꾸면 다른 탭에도 반영|
|**서버 렌더링(SSR)과의 충돌**|서버에서는 사용자 테마를 알 수 없는 문제를 처리|

## 설정 방법 (shadcn 방식)

**1. 설치**

```bash
npm install next-themes
```

**2. Provider 컴포넌트 만들기** (`components/theme-provider.tsx`)

```tsx
"use client"
import { ThemeProvider as NextThemesProvider } from "next-themes"

export function ThemeProvider({ children, ...props }: React.ComponentProps<typeof NextThemesProvider>) {
  return <NextThemesProvider {...props}>{children}</NextThemesProvider>
}
```

**3. 루트 레이아웃에 감싸기** (`app/layout.tsx`)

```tsx
<html lang="ko" suppressHydrationWarning>
  <body>
    <ThemeProvider
      attribute="class"          // <html class="dark"> 방식으로 적용
      defaultTheme="system"      // 기본값은 OS 설정 따르기
      enableSystem
      disableTransitionOnChange  // 테마 전환 순간 CSS 애니메이션 끄기
    >
      {children}
    </ThemeProvider>
  </body>
</html>
```

`suppressHydrationWarning`은 꼭 넣어야 합니다. next-themes가 브라우저에서 `<html>`의 class를 바꾸기 때문에, 이 속성이 없으면 서버 HTML과 다르다는 경고가 뜹니다.

## 테마 전환: useTheme

```tsx
"use client"
import { useTheme } from "next-themes"
import { Moon, Sun } from "lucide-react"

export function ModeToggle() {
  const { setTheme, resolvedTheme } = useTheme()
  return (
    <Button variant="outline" size="icon"
      onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}>
      <Sun className="dark:hidden" />
      <Moon className="hidden dark:block" />
    </Button>
  )
}
```

|반환값|의미|
|---|---|
|`theme`|사용자가 선택한 값 (`light`, `dark`, `system`)|
|`resolvedTheme`|실제 적용된 값. `system`이면 `light`나 `dark`로 풀어서 줌|
|`setTheme(name)`|테마 변경|
|`systemTheme`|OS의 현재 설정|
|`themes`|사용 가능한 테마 목록|

## shadcn/ui와 연결되는 방식

shadcn의 색상은 `globals.css`에 CSS 변수로 정의되어 있습니다. `:root`에 라이트 색상이, `.dark`에 다크 색상이 들어 있습니다. next-themes가 `<html>`에 `dark` class를 붙이거나 떼면 모든 컴포넌트 색이 한꺼번에 바뀝니다. 그래서 컴포넌트 코드를 하나도 고치지 않아도 다크 모드가 적용됩니다.

## 주의할 점

- **화면을 그리기 전에는 테마 값을 알 수 없습니다.** 첫 렌더링에서 `theme`가 `undefined`일 수 있습니다. 아이콘을 테마에 따라 다르게 그린다면, 위 예제처럼 CSS(`dark:hidden`)로 처리하는 게 안전합니다.
- **Next.js가 아닌 환경**(Vite 등)에서도 동작은 하지만, shadcn 문서는 Vite용으로 직접 만든 ThemeProvider 예제를 따로 제공합니다.
- 테마는 라이트와 다크만 쓸 수 있는 게 아닙니다. `themes={["light", "dark", "blue"]}`처럼 테마를 여러 개 둘 수도 있습니다.