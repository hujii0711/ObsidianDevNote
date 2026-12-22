@dnd-kit/modifiers는 @dnd-kit/core의 보조 패키지로, **드래그 중인 요소의 이동을 제한하거나 보정**합니다. "세로로만 움직이게", "부모 영역 밖으로 못 나가게", "격자에 딱딱 맞춰지게" 같은 규칙을 한 줄로 걸 수 있습니다.

## 동작 원리

드래그하는 동안 dnd-kit은 매 순간 요소의 이동량(`transform`의 x, y)을 계산합니다. modifier는 이 값을 **화면에 적용하기 직전에 가로채서 바꾸는 함수**입니다. 예를 들어 `restrictToVerticalAxis`는 x값을 항상 0으로 바꿔서 좌우 이동을 막습니다.

## 기본 제공 modifier

|modifier|동작|활용 예|
|---|---|---|
|`restrictToVerticalAxis`|세로로만 이동|목록·표 행 순서 변경|
|`restrictToHorizontalAxis`|가로로만 이동|탭 순서 변경, 가로 타임라인|
|`restrictToParentElement`|부모 요소 영역 안에서만 이동|카드 안 항목 정렬|
|`restrictToFirstScrollableAncestor`|가장 가까운 스크롤 영역 안에서만 이동|스크롤되는 목록|
|`restrictToWindowEdges`|브라우저 창 밖으로 못 나가게|떠 있는 패널, 위젯|
|`createSnapModifier(size)`|지정한 px 간격의 격자에 맞춰 이동|대시보드 위젯 배치, 레이아웃 편집기|
|`snapCenterToCursor`|요소 중심을 마우스 커서 위치에 맞춤|`DragOverlay` 미리보기 위치 보정|

## 사용법

```bash
npm install @dnd-kit/modifiers
```

`modifiers` 배열로 넘기며, 여러 개를 같이 쓰면 **앞에서부터 순서대로** 적용됩니다.

```tsx
import { DndContext } from "@dnd-kit/core"
import { restrictToVerticalAxis, restrictToParentElement } from "@dnd-kit/modifiers"

<DndContext modifiers={[restrictToVerticalAxis, restrictToParentElement]}>
  {/* 세로로만, 부모 영역 안에서만 이동 */}
</DndContext>
```

**격자 맞춤**

```tsx
import { createSnapModifier } from "@dnd-kit/modifiers"

const snapToGrid = createSnapModifier(20)   // 20px 단위로 이동
<DndContext modifiers={[snapToGrid]}>...</DndContext>
```

## 적용 위치

|위치|범위|
|---|---|
|`<DndContext modifiers={...}>`|그 컨텍스트 안의 모든 드래그에 적용|
|`<DragOverlay modifiers={...}>`|마우스를 따라다니는 미리보기에만 적용|

예를 들어 실제 항목은 세로로만 움직이게 하고, 미리보기는 창 밖으로 나가지 않게만 막는 식으로 따로 걸 수 있습니다.

## 직접 만들기

modifier는 단순한 함수라서 직접 만들 수도 있습니다.

```tsx
import type { Modifier } from "@dnd-kit/core"

// 위로는 못 올라가게 (아래로만 이동)
const restrictToDownward: Modifier = ({ transform }) => ({
  ...transform,
  y: Math.max(0, transform.y),
})
```

함수는 `transform`과 함께 드래그 중인 요소의 크기, 컨테이너 영역, 창 크기 같은 정보를 받습니다. 그래서 "특정 영역 안에서만" 같은 조건도 구현할 수 있습니다.

## 참고

modifier는 **보이는 움직임만** 바꿉니다. 어디에 놓였는지 판정하는 것(`collisionDetection`)이나 놓은 뒤 데이터를 바꾸는 것(`onDragEnd`)은 따로 처리해야 합니다. shadcn `dashboard-01` 블록의 표는 `restrictToVerticalAxis` 하나만 써서 행이 위아래로만 움직이게 합니다.