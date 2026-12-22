
TanStack Query는 쉽게 말해 **서버(DB 또는 API)에 저장된 데이터를 React 애플리케이션에서 조회하고, 캐싱하고, 갱신하고, 동기화하기 위해 사용하는 라이브러리**입니다.

단순히 API 호출을 편하게 해주는 것이 아니라, API 호출 이후 발생하는 데이터 관리 문제를 해결하는 것이 핵심입니다.

특히 Next.js App Router에서는 Server Component와 함께 사용하면 효과적입니다.

# **1. TanStack Query를 사용하는 대표적인 상황**

실무에서 자주 사용하는 상황을 살펴보겠습니다.

|상황|TanStack Query 활용|
|---|---|
|로그인 사용자 정보 조회|사용자 정보 캐싱|
|게시판 목록 조회|목록 데이터 캐싱|
|게시글 상세 조회|상세 데이터 관리|
|게시글 등록/수정/삭제|Mutation 및 캐시 갱신|
|실시간에 가까운 데이터 갱신|주기적 Refetch|
|무한 스크롤|Infinite Query|
|페이지네이션|페이지별 데이터 관리|
|여러 컴포넌트에서 동일 API 사용|중복 요청 방지 및 캐시 공유|
|네트워크 오류|재시도 처리|
|화면 이동 후 재방문|기존 캐시 활용|

# **2. 구체적인 활용 사례**

## **사례 ① 로그인 사용자 정보 조회**

예를 들어 로그인한 사용자의 정보를 API로 조회한다고 가정하겠습니다.

```
'use client';

import { useQuery } from '@tanstack/react-query';

async function getUser() {
  const response = await fetch('/api/user');

  if (!response.ok) {
    throw new Error('사용자 조회 실패');
  }

  return response.json();
}

export default function UserProfile() {
  const { data, isLoading, error } = useQuery({
    queryKey: ['user'],
    queryFn: getUser,
    staleTime: 1000 * 60 * 5,
  });

  if (isLoading) return <div>Loading...</div>;
  if (error) return <div>Error</div>;

  return <div>{data.name}</div>;
}
```

여기서 중요한 부분은 다음과 같습니다.

```
queryKey: ['user'],
staleTime: 1000 * 60 * 5,
```

- `queryKey`: 사용자 정보를 식별하는 캐시 키
    
- `staleTime`: 5분 동안 데이터를 신선한 상태로 취급
    

다른 컴포넌트에서도 다음과 같이 호출하면 동일한 Query Cache를 공유합니다.

```
const { data } = useQuery({
  queryKey: ['user'],
  queryFn: getUser,
});
```

같은 QueryClient를 사용하고 캐시가 유효하다면 불필요한 API 요청을 줄일 수 있습니다.

## **사례 ② 게시판 CRUD**

실무에서 가장 대표적인 활용 사례입니다.

게시판 목록을 조회하고 게시글을 등록하는 상황입니다.

**게시글 목록 조회**

```
const { data } = useQuery({
  queryKey: ['posts'],
  queryFn: getPosts,
});
```

**게시글 등록**

```
const queryClient = useQueryClient();

const mutation = useMutation({
  mutationFn: createPost,

  onSuccess: () => {
    queryClient.invalidateQueries({
      queryKey: ['posts'],
    });
  },
});
```

여기서 중요한 것은 다음 코드입니다.

```
queryClient.invalidateQueries({
  queryKey: ['posts'],
});
```

게시글 등록이 성공하면 기존 게시글 목록 캐시를 무효화합니다.

그러면 해당 Query가 다시 조회되어 최신 게시글 목록으로 갱신됩니다.

**1. 게시글 목록 조회**

useQuery(['posts'])

**2. 게시글 등록**

useMutation(createPost)

**3. 기존 캐시 무효화**

invalidateQueries(['posts'])

**4. 최신 게시글 목록 재조회**

Query 재실행

이런 식으로 서버 데이터와 화면의 데이터가 일치하도록 관리합니다.

## **사례 ③ 대시보드 데이터 자동 갱신**

예를 들어 금융 시스템의 대시보드를 개발한다고 가정하겠습니다.

- 현재 거래 건수
    
- 당일 매출
    
- 처리 대기 건수
    
- 장애 발생 건수
    

이러한 데이터는 일정 시간마다 서버에서 다시 조회해야 할 수 있습니다.

```
const { data } = useQuery({
  queryKey: ['dashboard'],
  queryFn: getDashboard,
  refetchInterval: 10000,
});
```

`refetchInterval: 10000`은 10초마다 데이터를 재조회한다는 의미입니다.

WebSocket이나 SSE를 사용하지 않고도 주기적으로 데이터를 최신화할 수 있습니다.

## **사례 ④ 무한 스크롤**

게시판이나 상품 목록에서 스크롤할 때마다 다음 페이지를 가져오는 경우입니다.

```
const query = useInfiniteQuery({
  queryKey: ['posts'],
  queryFn: ({ pageParam }) => getPosts(pageParam),
  initialPageParam: 1,

  getNextPageParam: (lastPage, pages) => {
    return lastPage.hasNext
      ? pages.length + 1
      : undefined;
  },
});
```

다음 페이지를 가져오는 기능도 별도로 직접 구현할 필요 없이 제공되는 API를 활용할 수 있습니다.

# **3. TanStack Query가 해결하는 문제**

TanStack Query가 없다면 일반적으로 다음과 같이 구현해야 합니다.

```
const [users, setUsers] = useState([]);
const [loading, setLoading] = useState(false);
const [error, setError] = useState(null);

useEffect(() => {
  async function fetchUsers() {
    try {
      setLoading(true);

      const response = await fetch('/api/users');
      const result = await response.json();

      setUsers(result);
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  }

  fetchUsers();
}, []);
```

이 방식은 기본적인 조회는 가능하지만 다음 문제를 직접 해결해야 합니다.

- 캐싱
    
- 중복 API 요청 방지
    
- 재조회 시점 관리
    
- 데이터 갱신
    
- 오류 재시도
    
- 페이지네이션
    
- 컴포넌트 간 데이터 공유
    
- 이전 데이터와 최신 데이터의 동기화
    

TanStack Query를 사용하면 이런 기능을 체계적으로 관리할 수 있습니다.

# **4. Redux Toolkit과 TanStack Query의 차이**

이 부분이 가장 중요합니다.

두 라이브러리는 데이터를 관리한다는 점에서는 비슷하지만 관리 대상이 다릅니다.

|구분|Redux Toolkit|TanStack Query|
|---|---|---|
|주 목적|클라이언트 상태 관리|서버 상태 관리|
|API 호출|직접 구현 또는 RTK Query|useQuery|
|캐싱|직접 구현 또는 RTK Query|기본 지원|
|데이터 재조회|직접 구현|기본 지원|
|서버 데이터 동기화|직접 구현|기본 지원|
|UI 상태|적합|주 목적 아님|
|모달 열림 여부|적합|부적합|
|게시판 목록|RTK Query 활용 가능|적합|

참고로 Redux Toolkit에도 서버 데이터 관리를 위한 RTK Query가 있습니다. 따라서 TanStack Query만이 서버 상태 관리 방법인 것은 아닙니다.

# **5. Next.js App Router에서의 실제 운용 구조**

Next.js에서는 다음과 같은 조합을 추천합니다.

## **Next.js 애플리케이션**

**Server Component**

- 최초 페이지 렌더링
    
- DB 데이터 조회
    
- 인증 및 권한 확인
    

**TanStack Query**

- API 데이터 조회
    
- 캐싱 및 재조회
    
- CRUD 데이터 갱신
    
- 서버 데이터 동기화
    

**Redux Toolkit / Zustand**

- 로그인 UI 상태
    
- 메뉴 및 모달 상태
    
- 화면 설정
    
- 클라이언트 전역 상태
    

예를 들어 관리자 시스템을 개발한다면 다음과 같이 구분할 수 있습니다.

- 사용자 목록 조회 → TanStack Query
    
- 사용자 등록 및 수정 → TanStack Query
    
- 거래 내역 조회 → TanStack Query
    
- 대시보드 통계 → TanStack Query
    
- 사이드바 열림/닫힘 → Zustand
    
- 현재 선택된 메뉴 → Zustand
    
- 모달 표시 여부 → Zustand
    

# **6. 언제 TanStack Query를 도입하는 것이 좋은가?**

다음 기준으로 판단하면 됩니다.

|프로젝트 유형|도입 필요성|
|---|---|
|단순 정적 웹사이트|낮음|
|간단한 CRUD 시스템|보통|
|관리자 대시보드|높음|
|금융·보험 업무 시스템|높음|
|실시간 데이터 관리|높음|
|복잡한 데이터 조회 및 필터링|높음|

**결론적으로 TanStack Query는 API를 호출하는 기술이라기보다 API로 가져온 서버 데이터를 애플리케이션 전체에서 효율적으로 관리하는 기술입니다.**

특히 기존 Redux Toolkit을 사용하던 개발자라면 다음 개념을 구분해서 학습하는 것이 좋습니다.

1. `useQuery`와 Query Cache
    
2. `useMutation`과 invalidateQueries
    
3. `staleTime`과 `gcTime`
    
4. Query Key 설계
    
5. Prefetching과 Hydration
    
6. Next.js Server Component와 TanStack Query 연동
    

이 중에서도 **Query Cache, staleTime, invalidateQueries** 세 가지를 이해하면 TanStack Query를 실제 프로젝트에 적용하는 데 큰 도움이 됩니다.