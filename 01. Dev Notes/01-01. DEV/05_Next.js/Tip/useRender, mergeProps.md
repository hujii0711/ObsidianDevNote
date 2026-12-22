두 함수 모두 **Base UI**(`@base-ui/react`)에 들어 있는 유틸입니다. shadcn/ui를 Base UI 기반(`init -b base`)으로 설치하면 Button, Badge 같은 컴포넌트 안에서 이 두 함수를 함께 씁니다. 한 줄로 요약하면 다음과 같습니다.

- **useRender**: 컴포넌트가 실제로 렌더링할 태그를 사용하는 쪽에서 바꿀 수 있게 해 줍니다.
- **mergeProps**: 컴포넌트 내부 props와 외부에서 받은 props를 충돌 없이 합칩니다.

## useRender

기본 태그를 가지면서도 사용하는 쪽에서 `render` prop으로 렌더링 요소를 바꿀 수 있는 커스텀 컴포넌트를 만드는 훅입니다. Radix를 써 보셨다면 `asChild`를 떠올리면 됩니다. Radix의 `asChild`는 Base UI에서 `render` prop으로 대체됩니다.

```ts
const element = useRender({ defaultTagName, render, props, ref, state, enabled })
```

|파라미터|역할|
|---|---|
|`defaultTagName`|`render`가 없을 때 쓰는 기본 태그 (기본값 `'div'`)|
|`render`|바꿔 넣을 요소. `<a />` 같은 요소나 `(props, state) => ...` 형태의 함수를 받음|
|`props`|요소에 넘길 props (보통 `mergeProps` 결과)|
|`ref`|내부 ref와 외부 ref를 합칠 때 사용. 배열로도 받음|
|`state`|컴포넌트 상태. `render` 함수의 두 번째 인자로 전달되고, 자동으로 `data-*` 속성이 됨|
|`enabled`|`false`이면 `null`을 반환 (조건부 렌더링)|

`state`를 쓰면 CSS에서 상태별 스타일을 걸 수 있습니다. 예를 들어 `state: { active: true }`를 넘기면 요소에 `data-active` 속성이 붙어서 Tailwind의 `data-[active]:bg-primary` 같은 선택자로 스타일링할 수 있습니다.

## mergeProps

여러 props 객체를 하나로 합칩니다. 인자는 왼쪽에서 오른쪽 순서로 병합되며, 뒤의 객체 속성이 앞의 속성을 덮어씁니다. 다만 단순한 `{...a, ...b}`와 달리, 덮어쓰면 안 되는 속성은 따로 처리합니다.

|속성|병합 방식|
|---|---|
|이벤트 핸들러 (`onClick` 등)|덮어쓰지 않고 모두 실행|
|`className`|문자열을 이어 붙임|
|`style`|객체를 합침|
|그 밖의 props|뒤의 값(외부 props)이 우선|

예를 들어 컴포넌트 내부의 `onClick`과 사용하는 쪽의 `onClick`이 모두 실행되기 때문에, 내부 동작이 깨지지 않습니다.

## 함께 쓰는 예 (shadcn Badge와 같은 패턴)

```tsx
import { mergeProps } from "@base-ui/react/merge-props"
import { useRender } from "@base-ui/react/use-render"
import { cn } from "@/lib/utils"

function Badge({ className, render, ...props }: useRender.ComponentProps<"span">) {
  return useRender({
    defaultTagName: "span",                       // 기본은 <span>
    render,                                       // 외부에서 태그 교체 가능
    props: mergeProps<"span">(
      { className: cn("inline-flex rounded-md px-2 text-xs", className) },
      props                                       // 외부 props(onClick 등) 병합
    ),
  })
}
```

사용하는 쪽에서는 이렇게 씁니다.

```tsx
<Badge>New</Badge>                         {/* <span>으로 렌더링 */}
<Badge render={<a href="/new" />}>New</Badge>   {/* 스타일은 그대로, <a> 링크로 렌더링 */}
```

## 이 방식을 쓰는 이유

- **시맨틱 유지**: 버튼 스타일을 그대로 쓰면서 실제 태그는 `<a>`나 Next.js `<Link>`로 바꿀 수 있습니다. 링크를 `<button>`으로 감싸는 잘못된 마크업을 피할 수 있습니다.
- **동작 보존**: 태그를 바꿔도 내부 이벤트 핸들러, ref, 접근성 속성이 `mergeProps`로 합쳐지기 때문에 동작이 유지됩니다.

주의할 점도 있습니다. 태그를 바꿀 때는 `type="button"`처럼 특정 태그에만 유효한 속성에 주의해야 합니다. 예를 들어 Button을 `<a>`로 바꾸면 `type`이나 `disabled` 속성은 의미가 없어집니다.