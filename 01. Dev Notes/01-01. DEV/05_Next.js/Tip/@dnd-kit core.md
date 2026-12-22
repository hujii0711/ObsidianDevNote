
@dnd-kit/core는 **React에서 드래그 앤 드롭을 구현하는 라이브러리**입니다. 칸반 보드, 목록 순서 바꾸기, 대시보드 위젯 배치 같은 기능에 씁니다. shadcn/ui의 `dashboard-01` 블록에서도 표의 행을 끌어서 순서를 바꾸는 데 이 라이브러리를 사용합니다.

## 특징

- **가볍고 모듈식**: 핵심 패키지는 작고, 필요한 기능만 패키지를 추가해서 씁니다.
- **마우스, 터치, 키보드 모두 지원**: 브라우저 기본 드래그 API(HTML5 DnD)에 의존하지 않기 때문에 모바일 터치에서도 잘 동작합니다.
- **접근성**: 키보드만으로도 끌어서 옮길 수 있고, 스크린리더 안내 문구도 제공합니다.
- **스타일은 직접**: UI를 정해 두지 않고 동작만 제공합니다. 그래서 shadcn 컴포넌트와 조합하기 좋습니다.

## 패키지 구성

|패키지|역할|
|---|---|
|`@dnd-kit/core`|기본 엔진 (끌기, 놓기, 충돌 감지)|
|`@dnd-kit/sortable`|목록 순서 바꾸기 (가장 많이 씀)|
|`@dnd-kit/modifiers`|이동 제한 (세로로만, 부모 영역 안에서만 등)|
|`@dnd-kit/utilities`|CSS transform 변환 등 보조 함수|

```bash
npm install @dnd-kit/core @dnd-kit/sortable @dnd-kit/modifiers @dnd-kit/utilities
```

## 핵심 개념

|요소|역할|
|---|---|
|`DndContext`|드래그 영역 전체를 감싸는 Provider. 이벤트(`onDragEnd` 등)를 여기서 받음|
|`useDraggable`|끌 수 있는 요소로 만드는 훅|
|`useDroppable`|놓을 수 있는 영역으로 만드는 훅|
|`DragOverlay`|끄는 동안 마우스를 따라다니는 미리보기|
|`sensors`|입력 방식(마우스, 터치, 키보드)과 시작 조건 설정|
|`collisionDetection`|어느 영역 위에 놓였는지 판정하는 방식|

## 예제: 목록 순서 바꾸기

```tsx
import { DndContext, closestCenter, PointerSensor, KeyboardSensor, useSensor, useSensors } from "@dnd-kit/core"
import { SortableContext, useSortable, arrayMove, verticalListSortingStrategy } from "@dnd-kit/sortable"
import { restrictToVerticalAxis } from "@dnd-kit/modifiers"
import { CSS } from "@dnd-kit/utilities"

function SortableItem({ id }: { id: string }) {
  const { attributes, listeners, setNodeRef, transform, transition } = useSortable({ id })
  return (
    <div ref={setNodeRef} {...attributes} {...listeners}
      style={{ transform: CSS.Transform.toString(transform), transition }}
      className="rounded-md border p-3">
      {id}
    </div>
  )
}

export function SortableList() {
  const [items, setItems] = useState(["메뉴A", "메뉴B", "메뉴C"])
  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 5 } }),  // 5px 이상 움직여야 드래그 시작
    useSensor(KeyboardSensor)
  )

  return (
    <DndContext
      sensors={sensors}
      collisionDetection={closestCenter}
      modifiers={[restrictToVerticalAxis]}
      onDragEnd={({ active, over }) => {
        if (over && active.id !== over.id) {
          setItems((prev) => arrayMove(prev, prev.indexOf(active.id as string), prev.indexOf(over.id as string)))
        }
      }}
    >
      <SortableContext items={items} strategy={verticalListSortingStrategy}>
        {items.map((id) => <SortableItem key={id} id={id} />)}
      </SortableContext>
    </DndContext>
  )
}
```

`activationConstraint`를 넣는 이유가 있습니다. 넣지 않으면 단순 클릭도 드래그로 인식되어 버튼이나 링크가 눌리지 않을 수 있습니다.

## 활용 예

|기능|사용 패키지|
|---|---|
|표 행 순서 변경 (shadcn Data Table)|core + sortable + modifiers|
|칸반 보드 (열 사이 카드 이동)|core + sortable (`SortableContext` 여러 개)|
|대시보드 위젯 배치|core + sortable (`rectSortingStrategy`)|
|파일을 폴더로 끌어 넣기|core (`useDraggable` + `useDroppable`)|

## 참고: 새 버전 @dnd-kit/react

dnd-kit은 구조를 새로 설계한 차세대 버전을 개발하고 있습니다. 프레임워크와 무관한 코어(@dnd-kit/abstract), DOM 구현(@dnd-kit/dom), 그리고 각 프레임워크용 얇은 어댑터로 나뉜 계층 구조이고, React용 어댑터는 `@dnd-kit/react`입니다. 다만 현재 shadcn 블록과 대부분의 예제·자료는 여전히 `@dnd-kit/core` 기반입니다. 지금 시작한다면 `@dnd-kit/core`를 쓰고, 새 버전의 안정화 소식을 지켜보는 쪽을 권합니다.