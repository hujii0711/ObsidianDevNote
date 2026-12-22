
Recharts는 **React용 차트 라이브러리**입니다. 내부는 D3를 기반으로 하지만, 사용하는 쪽에서는 D3를 몰라도 **React 컴포넌트를 조합하는 방식**으로 차트를 그릴 수 있습니다. shadcn/ui의 Chart 컴포넌트도 Recharts 위에 만들어져 있습니다.

## 특징

- **컴포넌트 조합 방식**: 축, 격자, 툴팁, 범례를 각각 태그로 넣고 빼서 차트를 구성합니다.
- **SVG 렌더링**: 화면 크기에 맞게 선명하게 그려지고, CSS로 스타일을 바꾸기 쉽습니다.
- **기본 기능 포함**: 애니메이션, 툴팁, 범례, 반응형 크기 조정이 기본으로 들어 있습니다.
- **데이터는 객체 배열로 넘깁니다**: API 응답을 거의 그대로 넣을 수 있습니다.

## 주요 차트 종류

|컴포넌트|차트|대시보드 활용 예|
|---|---|---|
|`LineChart`|선|일별·월별 추이|
|`AreaChart`|영역|누적 추이, 트래픽|
|`BarChart`|막대|항목별 비교, 월별 실적|
|`PieChart`|원형·도넛|구성 비율|
|`RadarChart`|레이더|여러 지표 비교|
|`RadialBarChart`|원형 막대|목표 달성률|
|`ScatterChart`|산점도|두 값의 상관관계|
|`ComposedChart`|혼합|막대와 선을 함께 표시|

## 기본 사용법

```tsx
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts"

const data = [
  { month: "1월", 입금: 186, 출금: 80 },
  { month: "2월", 입금: 305, 출금: 200 },
  { month: "3월", 입금: 237, 출금: 120 },
]

<ResponsiveContainer width="100%" height={300}>
  <BarChart data={data}>
    <CartesianGrid vertical={false} />      {/* 격자선 */}
    <XAxis dataKey="month" />               {/* X축: month 필드 */}
    <YAxis />
    <Tooltip />                             {/* 마우스를 올리면 값 표시 */}
    <Legend />                              {/* 범례 */}
    <Bar dataKey="입금" fill="#2563eb" />    {/* 막대 시리즈 1 */}
    <Bar dataKey="출금" fill="#94a3b8" />    {/* 막대 시리즈 2 */}
  </BarChart>
</ResponsiveContainer>
```

`dataKey`로 데이터 배열의 어떤 필드를 그릴지 지정합니다. `<Bar>`를 `<Line>`으로 바꾸고 `BarChart`를 `LineChart`로 바꾸면 선 차트가 됩니다.

## shadcn/ui Chart와의 관계

shadcn의 Chart는 Recharts를 감싼 **얇은 래퍼**입니다. 차트 자체는 Recharts 컴포넌트를 그대로 쓰고, shadcn은 다음 부분만 더해 줍니다.

|shadcn 요소|역할|
|---|---|
|`ChartContainer`|반응형 크기 조정과 테마 색상 연결 (`ResponsiveContainer` 대체)|
|`ChartConfig`|시리즈별 라벨, 색상, 아이콘을 한곳에서 정의|
|`ChartTooltipContent`|shadcn 스타일로 다듬은 툴팁|
|`ChartLegendContent`|shadcn 스타일로 다듬은 범례|

```tsx
const chartConfig = {
  입금: { label: "입금", color: "var(--chart-1)" },
  출금: { label: "출금", color: "var(--chart-2)" },
} satisfies ChartConfig

<ChartContainer config={chartConfig} className="h-[300px] w-full">
  <BarChart data={data}>
    <XAxis dataKey="month" />
    <ChartTooltip content={<ChartTooltipContent />} />
    <Bar dataKey="입금" fill="var(--color-입금)" />
    <Bar dataKey="출금" fill="var(--color-출금)" />
  </BarChart>
</ChartContainer>
```

이렇게 하면 색상이 `globals.css`의 `--chart-1`~`--chart-5` 변수와 연결됩니다. 그래서 앞에서 본 next-themes로 다크 모드를 켜면 차트 색도 함께 바뀝니다.

## 장단점

|장점|단점|
|---|---|
|React 방식이라 배우기 쉬움|데이터가 수만 건 이상이면 느려짐 (SVG 방식의 한계)|
|대시보드용 기본 차트는 대부분 지원|아주 특수한 차트는 직접 만들기 어려움|
|커스터마이징 범위가 넓음|서버 컴포넌트에서는 쓸 수 없어 `"use client"`가 필요|

일반적인 업무용 대시보드라면 Recharts와 shadcn Chart 조합으로 충분합니다. 실시간 대량 데이터나 복잡한 금융 차트가 필요하면 ECharts처럼 Canvas로 그리는 라이브러리를 함께 검토해 보세요.