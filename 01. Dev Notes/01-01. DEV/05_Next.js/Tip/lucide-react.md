lucide-react는 **아이콘을 React 컴포넌트로 쓰게 해 주는 라이브러리**입니다. 오픈소스 아이콘 세트인 Lucide를 React용으로 감싼 패키지로, shadcn/ui의 **기본 아이콘 라이브러리**입니다. 그래서 shadcn 컴포넌트를 `add`하면 의존성으로 자동 설치됩니다.

## 하는 일

- **아이콘 하나가 컴포넌트 하나**입니다. `<Search />`, `<ChevronDown />`, `<Trash2 />`처럼 아이콘을 태그로 바로 씁니다.
- **SVG로 렌더링**됩니다. 이미지 파일이나 아이콘 폰트가 아니라 인라인 SVG라서 크기를 키워도 깨지지 않고, CSS로 색을 바꿀 수 있습니다.
- **쓴 아이콘만 번들에 포함**됩니다(트리 셰이킹). 수천 개의 아이콘이 들어 있지만 import한 아이콘만 빌드 결과에 들어갑니다.

## 사용법

```bash
npm install lucide-react
```

```tsx
import { Search, Bell, Settings } from "lucide-react"

<Search />                                   {/* 기본 24px */}
<Bell size={16} color="red" />               {/* 크기, 색상 지정 */}
<Settings strokeWidth={1.5} className="text-muted-foreground" />
```

|prop|설명|기본값|
|---|---|---|
|`size`|가로·세로 크기|24|
|`color`|선 색상|`currentColor` (부모의 글자색을 따름)|
|`strokeWidth`|선 두께|2|
|`absoluteStrokeWidth`|크기를 바꿔도 선 두께를 일정하게 유지|false|
|그 밖의 속성|`className`, `onClick` 등 일반 SVG 속성|–|

색상 기본값이 `currentColor`라서 Tailwind의 `text-*` 클래스만으로 색을 바꿀 수 있습니다.

## shadcn/ui에서의 역할

- **컴포넌트 내부 아이콘**: Select의 화살표(`ChevronDown`), Checkbox의 체크(`Check`), Dialog의 닫기(`X`) 등이 lucide 아이콘입니다.
- **크기 자동 조정**: shadcn의 Button 등은 `[&_svg]:size-4` 같은 스타일을 갖고 있어서, 아이콘을 버튼 안에 넣기만 하면 크기가 맞춰집니다.

```tsx
<Button><Plus /> 등록</Button>
```

- **다른 아이콘 라이브러리로 교체**: `components.json`의 `iconLibrary` 설정으로 정해지며, 앞서 본 CLI 명령으로 바꿀 수 있습니다.

```bash
npx shadcn@latest migrate icons -f lucide -t tabler
```

필요한 아이콘은 [lucide.dev/icons](https://lucide.dev/icons)에서 검색하면 됩니다. 아이콘을 클릭하면 import할 컴포넌트 이름이 나옵니다.