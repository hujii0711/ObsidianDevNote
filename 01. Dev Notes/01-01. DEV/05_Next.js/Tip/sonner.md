
Sonner는 **React용 토스트 알림 라이브러리**입니다. "저장되었습니다"처럼 화면 구석에 잠깐 떴다가 사라지는 알림을 띄웁니다. shadcn/ui의 Toast 컴포넌트가 Sonner를 사용합니다. 원래는 shadcn에 직접 만든 Toast가 있었는데, 지금은 Sonner로 대체되었습니다.

## 특징

- **한 줄로 호출**: 상태 관리 없이 어디서든 `toast("메시지")` 한 줄이면 됩니다. React 컴포넌트 밖, 예를 들어 API 호출 함수 안에서도 호출할 수 있습니다.
- **쌓이는 애니메이션**: 알림이 여러 개 뜨면 카드처럼 겹쳐 쌓이고, 마우스를 올리면 펼쳐집니다.
- **스와이프로 닫기**: 모바일에서 밀어서 닫을 수 있습니다.
- **Promise 연동**: 로딩, 성공, 실패 상태를 알림 하나로 자동 전환합니다.

## 설정

**1. 설치** (shadcn 방식)

```bash
npx shadcn@latest add toast
```

Sonner 패키지와 shadcn 테마가 적용된 `<Toaster />` 컴포넌트가 함께 설치됩니다.

**2. 루트 레이아웃에 한 번만 배치**

```tsx
import { Toaster } from "@/components/ui/toast"

<body>
  {children}
  <Toaster position="top-right" richColors />
</body>
```

## 사용법

```tsx
import { toast } from "sonner"

toast("저장되었습니다")                          // 기본
toast.success("등록이 완료되었습니다")             // 성공
toast.error("저장에 실패했습니다")                 // 오류
toast.warning("입력값을 확인하세요")               // 경고
toast.info("새 버전이 있습니다")                   // 안내
toast.loading("처리 중...")                       // 로딩
```

**설명과 버튼 추가**

```tsx
toast("항목이 삭제되었습니다", {
  description: "2026-12-01 13:56",
  action: { label: "되돌리기", onClick: () => restore() },
  duration: 5000,                    // 5초 후 사라짐 (기본 4초)
})
```

**Promise 연동**: 저장 API 호출에 특히 유용합니다.

```tsx
toast.promise(saveData(), {
  loading: "저장 중...",
  success: "저장되었습니다",
  error: "저장에 실패했습니다",
})
```

**직접 닫기 / 내용 바꾸기**

```tsx
const id = toast.loading("업로드 중...")
toast.success("업로드 완료", { id })    // 같은 id면 기존 알림의 내용이 바뀜
toast.dismiss(id)                      // 특정 알림 닫기
toast.dismiss()                        // 전체 닫기
```

## Toaster 주요 옵션

|옵션|설명|
|---|---|
|`position`|위치 (`top-left`, `top-center`, `top-right`, `bottom-*`)|
|`richColors`|성공, 오류 등 종류별로 배경색 적용|
|`closeButton`|닫기(X) 버튼 표시|
|`expand`|겹치지 않고 처음부터 펼쳐서 표시|
|`visibleToasts`|동시에 보이는 최대 개수 (기본 3)|
|`duration`|기본 표시 시간|
|`theme`|`light`, `dark`, `system` (shadcn 버전은 next-themes와 자동 연동)|

## 언제 Toast를 쓰고 언제 다른 걸 쓸까

|상황|추천 컴포넌트|
|---|---|
|저장·삭제 완료처럼 결과만 알리면 될 때|**Toast**|
|사용자가 꼭 읽어야 하는 오류, 화면에 계속 보여야 하는 안내|**Alert**|
|삭제처럼 실행 전에 확인을 받아야 할 때|**Alert Dialog**|

Toast는 몇 초 뒤 사라지므로 중요한 오류를 Toast로만 알리면 사용자가 놓칠 수 있습니다. 업무 시스템에서는 저장 실패 같은 경우 Toast와 함께 화면 안의 Alert이나 입력 필드 오류 표시를 같이 쓰는 게 안전합니다.