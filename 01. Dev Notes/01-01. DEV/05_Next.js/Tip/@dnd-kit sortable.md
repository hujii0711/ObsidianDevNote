
@dnd-kit/sortable은 @dnd-kit/core 위에서 **목록의 순서를 바꾸는 기능**을 쉽게 만들어 주는 패키지입니다. core만 쓰면 "끌어서 놓기"까지만 되고, 다른 항목이 비켜나는 애니메이션이나 순서 계산은 직접 만들어야 합니다. sortable이 이 부분을 맡습니다. dnd-kit을 쓰는 경우 대부분 이 패키지를 함께 씁니다.

## 핵심 구성 요소

|요소|역할|
|---|---|
|`SortableContext`|정렬할 항목들을 감싸는 영역. 항목 id 목록과 정렬 방식을 받음|
|`useSortable`|각 항목을 정렬 가능하게 만드는 훅 (`useDraggable`과 `useDroppable`을 합친 것)|
|`arrayMove`|배열에서 항목을 다른 위치로 옮기는 함수|
|`arraySwap`|두 항목의 위치를 맞바꾸는 함수|
|`sortableKeyboardCoordinates`|키보드 방향키로 정렬할 때 이동 위치를 계산|

## 정렬 방식 (strategy)

|strategy|레이아웃|활용 예|
|---|---|---|
|`verticalListSortingStrategy`|세로 목록|표 행, 메뉴 순서|
|`horizontalListSortingStrategy`|가로 목록|탭, 가로 카드|
|`rectSortingStrategy`|격자 (기본값)|대시보드 위젯, 이미지 갤러리|
|`rectSwappingStrategy`|격자에서 두 항목 맞바꾸기|위치를 교환하는 배치|

목록이 길다면 레이아웃에 맞는 strategy를 지정해야 애니메이션이 자연스럽습니다.

## useSortable 반환값

```tsx
const {
  attributes,          // 접근성 속성 (role, tabIndex, aria-*)
  listeners,           // 드래그 시작 이벤트 (마우스, 터치, 키보드)
  setNodeRef,          // 항목 요소에 연결할 ref
  setActivatorNodeRef, // 드래그 손잡이 요소에 연결할 ref
  transform,           // 현재 이동량
  transition,          // 비켜날 때 쓰는 애니메이션
  isDragging,          // 지금 끌리고 있는지 여부
} = useSortable({ id })
```

## 예제: 손잡이로만 끌기

항목 전체가 아니라 손잡이 아이콘을 잡았을 때만 끌리게 하면, 항목 안의 버튼이나 입력칸을 문제없이 쓸 수 있습니다. 업무 화면에서는 이 방식을 많이 씁니다.

```tsx
import { useSortable } from "@dnd-kit/sortable"
import { CSS } from "@dnd-kit/utilities"
import { GripVertical } from "lucide-react"

function SortableRow({ id, name }: { id: string; name: string }) {
  const { attributes, listeners, setNodeRef, setActivatorNodeRef, transform, transition, isDragging } =
    useSortable({ id })

  return (
    <div
      ref={setNodeRef}
      style={{ transform: CSS.Transform.toString(transform), transition }}
      className={cn("flex items-center gap-2 rounded-md border p-2", isDragging && "opacity-50")}
    >
      <button ref={setActivatorNodeRef} {...attributes} {...listeners} className="cursor-grab">
        <GripVertical className="size-4 text-muted-foreground" />
      </button>
      <span>{name}</span>
      <Button size="sm" variant="ghost" className="ml-auto">수정</Button>
    </div>
  )
}
```

부모 쪽에서는 이렇게 감쌉니다.

```tsx
<DndContext
  sensors={useSensors(
    useSensor(PointerSensor),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates })
  )}
  collisionDetection={closestCenter}
  onDragEnd={({ active, over }) => {
    if (over && active.id !== over.id) {
      setItems((prev) => {
        const from = prev.findIndex((i) => i.id === active.id)
        const to = prev.findIndex((i) => i.id === over.id)
        return arrayMove(prev, from, to)
      })
    }
  }}
>
  <SortableContext items={items.map((i) => i.id)} strategy={verticalListSortingStrategy}>
    {items.map((i) => <SortableRow key={i.id} {...i} />)}
  </SortableContext>
</DndContext>
```

## 칸반처럼 여러 목록 사이 이동

`SortableContext`를 열마다 하나씩 두고, `onDragOver`에서 카드가 다른 열로 넘어갔는지 확인해 데이터를 옮깁니다.

```tsx
<DndContext onDragOver={handleMoveBetweenColumns} onDragEnd={handleReorder}>
  {columns.map((col) => (
    <SortableContext key={col.id} items={col.cardIds} strategy={verticalListSortingStrategy}>
      {/* 카드 목록 */}
    </SortableContext>
  ))}
  <DragOverlay>{/* 끌리는 카드 미리보기 */}</DragOverlay>
</DndContext>
```

## 주의할 점

- **`items`의 순서와 화면에 그리는 순서가 같아야** 합니다. 다르면 항목이 엉뚱한 위치로 튑니다.
- **id는 고유하고 바뀌지 않는 값**이어야 합니다. 배열 index를 id로 쓰면 순서가 바뀔 때 오동작합니다. DB의 PK를 쓰세요.
- 순서 변경 결과를 저장하려면 `onDragEnd`에서 바뀐 순서(예: `sortOrder` 값)를 API로 보내야 합니다. sortable은 화면의 상태만 바꿉니다.