
**보통은 `server/`, `client/` 폴더로 컴포넌트를 나누지 않습니다.** Next.js가 강제하는 구조도 없고, 실무에서는 기능(도메인) 단위로 묶고 그 안에서 경계를 관리하는 방식이 일반적입니다. 대신 **서버 전용 로직**(DB, 비밀 키 등)은 명확히 분리하는 것이 좋습니다.

## 컴포넌트를 폴더로 나누지 않는 이유

- **경계는 폴더가 아니라 import 그래프가 결정합니다.** App Router에서는 기본이 서버 컴포넌트이고, `'use client'` 파일이 import하는 모듈은 모두 클라이언트 번들에 포함됩니다.
- **양쪽에서 쓰이는 컴포넌트가 많습니다.** 훅이나 서버 API를 쓰지 않는 `Card` 같은 컴포넌트는 import하는 쪽에 따라 서버용도, 클라이언트용도 됩니다.
- **함께 수정되는 파일이 흩어집니다.** 상호작용이 추가되어 클라이언트 컴포넌트로 바뀌면 파일도 옮겨야 합니다.

## 추천 구조

```
src/
├─ app/                        # 라우팅, 데이터 조회, 조합
│  └─ videos/
│     ├─ page.tsx              # 서버
│     ├─ loading.tsx
│     └─ error.tsx             # 'use client' 필수
├─ features/
│  └─ videos/
│     ├─ components/
│     │  ├─ video-list.tsx     # 서버
│     │  └─ like-button.tsx    # 'use client'
│     ├─ actions.ts            # 'use server' (Server Actions)
│     ├─ queries.ts            # import 'server-only'
│     └─ types.ts
├─ components/ui/              # 공용 UI
└─ lib/
   ├─ db.ts                    # import 'server-only'
   └─ utils.ts                 # 공용
```

## 지켜야 할 원칙

**1. `'use client'`는 가능한 한 말단에 둡니다.** 페이지 전체가 아니라 상호작용이 필요한 부분만 분리합니다.

```tsx
// app/videos/page.tsx (서버)
import { getVideos } from '@/features/videos/queries'
import { LikeButton } from '@/features/videos/components/like-button'

export default async function Page() {
  const videos = await getVideos()
  return videos.map((v) => (
    <article key={v.id}>
      <h2>{v.title}</h2>
      <LikeButton videoId={v.id} />
    </article>
  ))
}
```

**2. 서버 전용 코드는 `server-only`로 보호합니다.** 클라이언트에서 import하면 빌드 에러가 나므로 폴더 이름보다 확실합니다.

```ts
// features/videos/queries.ts
import 'server-only'
import { db } from '@/lib/db'

export async function getVideos() {
  return db.video.findMany({ select: { id: true, title: true } })
}
```

**3. 클라이언트 안에 서버 컴포넌트를 넣을 때는 `children`으로 전달합니다.** 직접 import하면 클라이언트 코드로 취급됩니다.

```tsx
<Modal>          {/* 클라이언트 */}
  <VideoDetail /> {/* 서버 */}
</Modal>
```

**4. 서버에서 클라이언트로 넘기는 props는 직렬화 가능해야 합니다.** 일반 함수는 넘길 수 없고 Server Action은 가능합니다. 넘긴 값은 브라우저에 노출되므로 필요한 필드만 전달하세요.

## 자주 하는 오해

- **`'use server'`는 서버 컴포넌트 선언이 아닙니다.** Server Action을 선언하는 지시어이고, 외부에서 호출될 수 있으므로 함수 안에서 인증과 입력 검증을 해야 합니다.
- **클라이언트 컴포넌트도 서버에서 실행됩니다.** 첫 로드 시 HTML로 프리렌더링되므로 렌더링 중에 `window`에 바로 접근하면 에러가 날 수 있습니다.
- **모든 클라이언트 파일에 `'use client'`를 붙일 필요는 없습니다.** 서버에서 클라이언트로 넘어가는 진입점에만 있으면 됩니다.

팀에서 눈에 띄는 구분을 원한다면 폴더를 나누기보다 `like-button.client.tsx` 같은 **파일명 컨벤션**을 추천합니다. 다만 Next.js가 인식하는 규칙은 아니어서 `'use client'`는 여전히 필요합니다.