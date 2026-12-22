
두 개 모두 **Tailwind 클래스를 다루는 도구**인데, 맡은 일이 다릅니다.

- **cva**: 컴포넌트의 **변형(variant)별 스타일을 정의**합니다.
- **cn**: 클래스 문자열을 **조건에 따라 합치고, 충돌하는 클래스를 정리**합니다.

## cva (class-variance-authority)

Button처럼 `variant="destructive"`, `size="sm"` 같은 옵션에 따라 클래스가 달라지는 컴포넌트를 만들 때 씁니다. if문이나 삼항 연산자를 늘어놓는 대신, 변형별 클래스를 표처럼 선언합니다.

```tsx
const buttonVariants = cva(
  "inline-flex items-center rounded-md text-sm font-medium",   // 공통 클래스
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground",
        destructive: "bg-destructive text-white",
        outline: "border bg-background",
      },
      size: {
        sm: "h-8 px-3",
        default: "h-9 px-4",
        lg: "h-10 px-6",
      },
    },
    defaultVariants: { variant: "default", size: "default" },   // 지정하지 않았을 때 쓸 값
  }
)

buttonVariants({ variant: "outline", size: "sm" })
// → "inline-flex items-center rounded-md text-sm font-medium border bg-background h-8 px-3"
```

`compoundVariants`를 쓰면 "outline이면서 lg일 때만" 같은 조합 조건에도 클래스를 줄 수 있습니다.

**VariantProps**는 cva 정의에서 **props 타입을 자동으로 뽑아내는 TypeScript 타입**입니다.

```tsx
type ButtonProps = React.ComponentProps<"button"> & VariantProps<typeof buttonVariants>
// variant?: "default" | "destructive" | "outline"
// size?: "sm" | "default" | "lg"
```

변형을 추가하면 타입도 자동으로 따라오고, `variant="primry"`처럼 오타를 내면 컴파일 단계에서 잡힙니다.

## cn

두 가지 일을 한 번에 합니다.

1. **조건부 결합**: `false`, `null`, `undefined`는 버리고 나머지 클래스만 이어 붙입니다. 이전에는 clsx가 하던 일입니다.
2. **충돌 해결**: 같은 속성의 Tailwind 클래스가 겹치면 뒤의 것만 남깁니다. 이전에는 tailwind-merge가 하던 일입니다.

```tsx
cn("px-2 py-1", isActive && "bg-blue-500", { "text-white": isActive })

cn("px-4 bg-primary", "px-2")
// → "bg-primary px-2"   (px-4와 px-2가 충돌해서 뒤의 px-2만 남음)
```

2번이 중요한 이유가 있습니다. 컴포넌트 기본값이 `px-4`인데 사용하는 쪽에서 `className="px-2"`를 넘기면, 그냥 이어 붙일 때는 CSS 순서에 따라 결과가 들쭉날쭉합니다. cn은 바깥에서 넘긴 값이 항상 이기도록 보장합니다.

### `"cn"` 패키지는 최근에 바뀐 방식입니다

예전에는 프로젝트마다 `lib/utils.ts`에 clsx와 tailwind-merge를 감싼 함수를 직접 두고 `@/lib/utils`에서 import했습니다. 최근 변경으로 모든 shadcn 컴포넌트가 이제 cn 패키지에서 cn을 import합니다. 이 패키지는 tailwind-merge와 clsx를 대체하는 클래스 병합 엔진으로, API가 같고 기능도 모두 갖추고 있습니다. 기존 프로젝트는 다음 명령으로 옮길 수 있습니다.

```bash
npx shadcn@latest migrate cn
```

단, 이 마이그레이션은 Tailwind CSS v4를 쓰는 프로젝트에서 실행할 수 있습니다.

## 셋을 함께 쓰는 방식 (shadcn Button)

```tsx
function Button({ className, variant, size, ...props }: ButtonProps) {
  return (
    <button
      className={cn(buttonVariants({ variant, size }), className)}
      {...props}
    />
  )
}
```

흐름은 이렇습니다. **cva**가 variant와 size에 맞는 기본 클래스를 만들고, **cn**이 거기에 사용하는 쪽에서 넘긴 `className`을 덮어씌웁니다. 그 과정에서 **VariantProps**가 `variant`와 `size` 값의 타입을 검사합니다.