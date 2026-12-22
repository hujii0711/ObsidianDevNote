
@tanstack/react-table은 **표(테이블)의 동작 로직을 담당하는 헤드리스(headless) 라이브러리**입니다. 정렬, 필터, 페이징, 행 선택, 열 숨기기 같은 기능을 계산해 주지만, **화면은 그리지 않습니다.** 마크업과 스타일은 직접 작성합니다. shadcn/ui의 **Data Table**이 바로 이 라이브러리와 shadcn의 `Table` 컴포넌트를 조합한 것입니다.

## 헤드리스 방식인 이유

|일반 그리드 라이브러리|TanStack Table|
|---|---|
|정해진 디자인을 CSS로 덮어써야 함|디자인을 처음부터 원하는 대로|
|기능과 화면이 묶여 있음|로직만 제공, `<table>`·`<div>` 모두 가능|
|번들이 큼|가벼움|

shadcn처럼 디자인을 직접 관리하는 방식과 잘 맞습니다. 대신 화면 코드를 직접 써야 하므로 코드 양은 늘어납니다.

## 핵심 개념

|요소|역할|
|---|---|
|`ColumnDef`|열 정의 (어떤 필드를, 어떤 제목으로, 어떻게 표시할지)|
|`useReactTable`|데이터와 열 정의를 받아 표 인스턴스를 만드는 훅|
|Row Model|기능별 데이터 처리기 (정렬, 필터, 페이징 등을 각각 켬)|
|`flexRender`|열 정의의 header, cell을 화면에 그려 주는 함수|
|state|정렬, 필터, 선택 같은 표의 상태|

## 기본 사용법

**1. 열 정의**

```tsx
import type { ColumnDef } from "@tanstack/react-table"

type Account = { id: string; name: string; balance: number; status: "정상" | "해지" }

const columns: ColumnDef<Account>[] = [
  { accessorKey: "name", header: "고객명" },
  {
    accessorKey: "balance",
    header: "잔액",
    cell: ({ row }) => row.original.balance.toLocaleString() + "원",   // 표시 형식
  },
  {
    accessorKey: "status",
    header: "상태",
    cell: ({ getValue }) => <Badge>{getValue<string>()}</Badge>,       // 컴포넌트로 표시
  },
]
```

**2. 표 인스턴스 만들기**

```tsx
import { useReactTable, getCoreRowModel, getSortedRowModel,
         getFilteredRowModel, getPaginationRowModel } from "@tanstack/react-table"

const [sorting, setSorting] = useState<SortingState>([])

const table = useReactTable({
  data,
  columns,
  state: { sorting },
  onSortingChange: setSorting,
  getCoreRowModel: getCoreRowModel(),           // 필수
  getSortedRowModel: getSortedRowModel(),       // 정렬
  getFilteredRowModel: getFilteredRowModel(),   // 필터
  getPaginationRowModel: getPaginationRowModel(), // 페이징
})
```

**3. 화면 그리기** (shadcn Table과 조합)

```tsx
<Table>
  <TableHeader>
    {table.getHeaderGroups().map((hg) => (
      <TableRow key={hg.id}>
        {hg.headers.map((h) => (
          <TableHead key={h.id} onClick={h.column.getToggleSortingHandler()}>
            {flexRender(h.column.columnDef.header, h.getContext())}
          </TableHead>
        ))}
      </TableRow>
    ))}
  </TableHeader>
  <TableBody>
    {table.getRowModel().rows.map((row) => (
      <TableRow key={row.id}>
        {row.getVisibleCells().map((cell) => (
          <TableCell key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</TableCell>
        ))}
      </TableRow>
    ))}
  </TableBody>
</Table>
```

## 주요 기능

|기능|켜는 방법|자주 쓰는 API|
|---|---|---|
|정렬|`getSortedRowModel`|`column.toggleSorting()`, `column.getIsSorted()`|
|필터|`getFilteredRowModel`|`column.setFilterValue()`, `setGlobalFilter()`|
|페이징|`getPaginationRowModel`|`nextPage()`, `previousPage()`, `setPageSize()`|
|행 선택|`enableRowSelection`|`row.toggleSelected()`, `getSelectedRowModel()`|
|열 숨기기|`columnVisibility` 상태|`column.toggleVisibility()`|
|그룹핑·펼치기|`getGroupedRowModel`, `getExpandedRowModel`|`row.toggleExpanded()`|
|열 고정·크기 조절|`columnPinning`, `enableColumnResizing`|`column.pin()`, `header.getResizeHandler()`|

## 서버 페이징 (업무 시스템에서 중요)

데이터가 수만 건이면 전체를 받아 브라우저에서 정렬하거나 페이징할 수 없습니다. 이때는 `manual` 옵션을 켜고, 상태가 바뀌면 API를 다시 호출합니다.

```tsx
const table = useReactTable({
  data: pageData,                 // 서버가 준 현재 페이지 데이터
  columns,
  rowCount: totalCount,           // 전체 건수 (페이지 수 계산용)
  state: { pagination, sorting },
  onPaginationChange: setPagination,
  onSortingChange: setSorting,
  manualPagination: true,         // 페이징은 서버가 함
  manualSorting: true,            // 정렬도 서버가 함
  getCoreRowModel: getCoreRowModel(),
})

// pagination, sorting이 바뀌면 → API 재호출
```

## 함께 쓰면 좋은 것

- **@tanstack/react-virtual**: 행이 수천 개 이상이면, 화면에 보이는 행만 그리는 가상 스크롤을 붙입니다.
- **@dnd-kit/sortable**: 앞서 본 것처럼 행 순서를 끌어서 바꿀 때 씁니다. shadcn `dashboard-01` 블록이 이 조합입니다.

## 정리

처음 배울 때는 개념이 많게 느껴질 수 있습니다. 하지만 shadcn의 Data Table 문서가 정렬, 필터, 페이징, 행 선택, 열 숨기기를 단계별 예제로 보여 주므로, 그 예제를 복사해 시작하고 필요한 기능만 덧붙이는 방식을 권합니다.