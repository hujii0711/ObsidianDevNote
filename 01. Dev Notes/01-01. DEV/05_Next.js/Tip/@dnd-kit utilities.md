
@dnd-kit/utilities는 dnd-kit의 다른 패키지들이 **내부에서 함께 쓰는 보조 함수 모음**입니다. 대부분은 내부용이고, 사용하는 쪽에서 직접 쓰는 것은 사실상 **`CSS` 객체 하나**입니다.

## 실제로 쓰는 것: CSS

dnd-kit은 드래그 중인 요소의 이동량을 `{ x, y, scaleX, scaleY }` 형태의 객체로 줍니다. 이 값을 style에 넣으려면 `translate3d(10px, 20px, 0)` 같은 CSS 문자열로 바꿔야 하는데, `CSS`가 이 변환을 해 줍니다.

```tsx
import { CSS } from "@dnd-kit/utilities"

const { transform, transition } = useSortable({ id })

<div style={{
  transform: CSS.Transform.toString(transform),
  transition,
}} />
```

|함수|변환 결과|언제 쓰나|
|---|---|---|
|`CSS.Transform.toString()`|`translate3d(x, y, 0) scaleX() scaleY()`|일반적인 경우 (sortable 기본)|
|`CSS.Translate.toString()`|`translate3d(x, y, 0)` (크기 변화 없음)|높이가 서로 다른 항목을 정렬할 때|
|`CSS.Scale.toString()`|`scaleX() scaleY()`|크기 변화만 필요할 때|
|`CSS.Transition.toString()`|`transform 250ms ease` 형태의 문자열|transition을 직접 만들 때|

### Transform과 Translate의 차이

높이가 다른 항목(예: 내용 길이가 제각각인 카드)을 `CSS.Transform`으로 정렬하면, 항목이 다른 항목의 크기에 맞춰 **늘어나거나 찌그러져 보일 수** 있습니다. 이럴 때는 `CSS.Translate`로 바꾸면 위치만 이동하고 크기는 유지됩니다.

```tsx
style={{ transform: CSS.Translate.toString(transform), transition }}
```

shadcn `dashboard-01`의 표 행처럼 높이가 같은 항목은 `CSS.Transform`으로 충분합니다.

## 그 밖의 유틸 (주로 내부용)

|분류|예시|용도|
|---|---|---|
|React 훅|`useCombinedRefs`, `useUniqueId`, `usePrevious`, `useLatestValue` 등|ref 합치기, 고유 id 생성, 이전 값 기억|
|이벤트|`getEventCoordinates`, `isKeyboardEvent`, `isTouchEvent`|마우스·터치·키보드 좌표 처리|
|환경 확인|`canUseDOM`, `getWindow`, `isHTMLElement`|서버 렌더링 환경에서 안전하게 DOM 접근|
|좌표 계산|`add`, `subtract`|좌표 더하기, 빼기|

이 함수들은 커스텀 센서나 커스텀 modifier를 직접 만들 때 쓸 수 있지만, 일반적인 정렬이나 칸반 구현에서는 쓸 일이 거의 없습니다.

## 정리

`npm install @dnd-kit/utilities`로 설치하고 `CSS.Transform.toString(transform)` 한 줄을 쓰기 위한 패키지라고 보면 됩니다. 크기는 매우 작고, sortable을 쓴다면 같이 설치해 두면 됩니다.