
Zod는 **TypeScript용 데이터 검증(validation) 라이브러리**입니다. "이 값은 문자열이고, 2자 이상이고, 이메일 형식이어야 한다" 같은 규칙을 **스키마**로 정의하면, 실제 데이터가 규칙에 맞는지 검사해 줍니다. 같은 스키마에서 **TypeScript 타입도 자동으로 만들어진다**는 점이 가장 큰 특징입니다.

## 쓰는 이유

TypeScript 타입은 **컴파일할 때만** 검사합니다. 사용자 입력, API 응답, URL 파라미터처럼 **실행 중에 들어오는 데이터**는 타입이 맞는지 보장하지 못합니다. Zod는 이런 실행 중 데이터를 검사하고, 그 결과를 타입으로도 연결해 줍니다.

|구분|TypeScript 타입|Zod 스키마|
|---|---|---|
|검사 시점|컴파일할 때|실행할 때|
|외부 데이터 검사|불가|가능|
|오류 메시지|없음|필드별 메시지 제공|
|타입 생성|–|`z.infer`로 자동 생성|

## 기본 사용법

```bash
npm install zod
```

```tsx
import { z } from "zod"

const userSchema = z.object({
  name: z.string().min(2, "이름은 2자 이상 입력하세요"),
  email: z.email("이메일 형식이 아닙니다"),
  age: z.number().int().min(19, "19세 이상만 가입할 수 있습니다").optional(),
  role: z.enum(["admin", "user"]),
})

type User = z.infer<typeof userSchema>
// { name: string; email: string; age?: number; role: "admin" | "user" }
```

**검사하기**

```tsx
userSchema.parse(data)          // 실패하면 예외(ZodError) 발생

const result = userSchema.safeParse(data)   // 예외 없이 결과 객체 반환
if (!result.success) {
  console.log(result.error.issues)   // 어떤 필드가 왜 틀렸는지
} else {
  result.data   // 검증된 데이터 (User 타입)
}
```

## 자주 쓰는 기능

|기능|예시|설명|
|---|---|---|
|기본 타입|`z.string()`, `z.number()`, `z.boolean()`, `z.date()`|타입 검사|
|형식|`z.email()`, `z.url()`, `z.uuid()`, `.regex(/.../)`|형식 검사|
|길이·범위|`.min()`, `.max()`, `.length()`|글자 수, 숫자 범위|
|선택·기본값|`.optional()`, `.nullable()`, `.default()`|빈 값 처리|
|열거형|`z.enum([...])`|정해진 값 중 하나|
|배열·객체|`z.array()`, `z.object()`|중첩 구조|
|형 변환|`z.coerce.number()`|`"123"` → `123` (폼 입력에 유용)|
|값 가공|`.transform(v => v.trim())`|검증 후 값 변환|
|사용자 규칙|`.refine()`|직접 만든 검증 조건|

**두 필드를 비교하는 검증** (비밀번호 확인 등)

```tsx
const signupSchema = z.object({
  password: z.string().min(8),
  confirm: z.string(),
}).refine((d) => d.password === d.confirm, {
  message: "비밀번호가 일치하지 않습니다",
  path: ["confirm"],      // 오류를 confirm 필드에 표시
})
```

## shadcn/ui 폼과 함께 쓰기

shadcn의 폼 예제는 **React Hook Form + Zod** 조합을 씁니다. Zod 스키마 하나로 입력 검증과 타입을 모두 처리합니다.

```bash
npm install react-hook-form @hookform/resolvers zod
```

```tsx
import { useForm } from "react-hook-form"
import { zodResolver } from "@hookform/resolvers/zod"

const form = useForm<z.infer<typeof userSchema>>({
  resolver: zodResolver(userSchema),    // Zod로 검증
  defaultValues: { name: "", email: "", role: "user" },
})
```

이렇게 연결하면 Zod에서 정의한 오류 메시지가 shadcn `Field` 컴포넌트의 오류 표시 영역에 자동으로 나타납니다.

## 그 밖의 활용

|위치|용도|
|---|---|
|API 응답|백엔드 응답이 예상한 형태인지 확인|
|Next.js 서버 액션, API 라우트|클라이언트에서 온 데이터를 서버에서 다시 검증|
|환경 변수|`.env` 값이 빠지거나 잘못되면 앱 시작 시 바로 오류|
|URL 검색 파라미터|`?page=abc` 같은 잘못된 값 걸러내기|

## 참고

- **클라이언트와 서버에서 같은 스키마를 함께 쓸 수 있습니다.** 화면 검증은 사용자 편의를 위한 것이라 우회할 수 있으므로, 서버에서도 같은 스키마로 다시 검증해야 안전합니다.
- 현재 버전은 **Zod 4**입니다. Zod 3 예제와 일부 문법이 다르니 참고하세요. 예를 들어 `z.string().email()`이 `z.email()`로 바뀌었고, 메시지 옵션은 `error` 사용이 권장됩니다. 검색해서 나오는 예제가 오래된 문법일 수 있습니다.