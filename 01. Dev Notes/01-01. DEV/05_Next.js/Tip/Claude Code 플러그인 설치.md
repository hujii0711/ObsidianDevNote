# **Claude Code Setup 플러그인 설치 계획 및 절차**

현재 Claude Code 환경을 기준으로 `claude-code-setup` 플러그인을 설치하기 위한 절차를 정리했습니다.

## **1. 현재 환경 및 상태**

|항목|현재 상태|
|---|---|
|Claude Code 버전|`2.1.217`|
|프로젝트 루트|`Demo/`|
|프론트엔드|`demo_next/`|
|백엔드|`demo_langgraph/`|
|`.claude/` 폴더|세 프로젝트 모두 없음|
|등록된 마켓플레이스|`superpowers-marketplace`|
|공식 마켓플레이스|미등록|
|플러그인 설치 상태|미설치|

**설치 대상 플러그인**

`claude-code-setup`

코드베이스를 분석하여 개발 자동화에 필요한 다음 항목을 추천하는 플러그인입니다.

- Hooks
    
- Skills
    
- MCP
    
- 기타 Claude Code 자동화 설정
    

## **2. 설치 범위 결정**

먼저 플러그인을 어느 프로젝트에 적용할지 결정해야 합니다.

|선택|설치 경로|적용 범위|
|---|---|---|
|A|`Demo/.claude/settings.json`|프론트엔드 + 백엔드 공통|
|B|`demo_next/.claude/settings.json`|프론트엔드 전용|
|C|`demo_langgraph/.claude/settings.json`|백엔드 전용|

추천

**A. Demo 루트에 설치**

현재 두 프로젝트를 `Demo/` 루트에서 함께 관리한다면 A가 적합합니다.

단, 루트에 공용 설정 파일을 만들기 전에 승인이 필요하므로 설치 범위를 먼저 확정해야 합니다.

## **3. 설치 절차**

전체 설치는 다음 5단계로 진행합니다.

1. **공식 마켓플레이스 등록**
    
    ```
    claude plugin marketplace add anthropics/claude-plugins-official
    ```
    
    플러그인을 다운로드할 수 있는 공식 카탈로그를 등록합니다.
    
2. **플러그인 이름 확인**
    
    Claude Code에서 `/plugin` 실행 후 Discover 탭에서 `setup` 검색
    
    정확한 플러그인 이름과 소속 마켓플레이스를 확인합니다.
    
3. **프로젝트 범위로 플러그인 설치**
    
    선택한 프로젝트 폴더로 이동한 뒤 실행합니다.
    
    ```
    cd <선택한 프로젝트 폴더>
    
    claude plugin install claude-code-setup@claude-plugins-official --scope project
    ```
    
4. **설치 결과 확인**
    
    - `.claude/settings.json` 생성 여부 확인
        
    - `enabledPlugins` 등록 여부 확인
        
    - Claude Code 새 세션 실행
        
    - `/plugin`의 Installed 탭에서 설치 확인
        
    
5. **선택 사항: 팀 공유 설정**
    
    `settings.json`의 `extraKnownMarketplaces`에 공식 마켓플레이스를 등록할 수 있습니다.
    
    다만 현재 `Demo/`는 Git 저장소가 아니므로 팀 공유 효과는 없습니다.
    

## **4. 각 단계별 상세 설명**

### **4.1 공식 마켓플레이스 등록**

```
claude plugin marketplace add anthropics/claude-plugins-official
```

이 명령은 플러그인을 설치하는 명령이 아닙니다.

플러그인을 내려받을 수 있는 카탈로그를 사용자 홈 디렉터리에 등록하는 작업입니다.

**실행 시 발생하는 작업**

1. GitHub의 `anthropics/claude-plugins-official` 저장소를 가져옵니다.
    
2. `~/.claude/plugins/marketplaces/` 아래에 카탈로그를 저장합니다.
    
3. 등록된 마켓플레이스 목록에 `claude-plugins-official`이 추가됩니다.
    
4. 이후 공식 마켓플레이스에 등록된 플러그인을 이름으로 설치할 수 있습니다.
    

**실행해도 변경되지 않는 항목**

- 프로젝트의 `.claude/settings.json`
    
- 프로젝트 코드
    
- 플러그인 설치 및 활성화 상태
    

### **4.2 마켓플레이스 등록 확인**

CLI에서 다음 명령을 실행합니다.

```
claude plugin marketplace list
```

예상 결과:

```
❯ superpowers-marketplace
  Source: GitHub (obra/superpowers-marketplace)

❯ claude-plugins-official
  Source: GitHub (anthropics/claude-plugins-official)
```

다른 확인 방법도 있습니다.

|확인 방법|위치|
|---|---|
|CLI|`claude plugin marketplace list`|
|대화형 UI|`/plugin` → Marketplaces|
|설정 파일|`~/.claude/plugins/known_marketplaces.json`|
|카탈로그 저장 위치|`~/.claude/plugins/marketplaces/`|

Windows 환경에서 `~`는 다음 위치입니다.

```
C:\Users\<사용자>\.claude\
```

### **4.3 플러그인 이름 확인**

Claude Code에서 다음을 실행합니다.

```
/plugin
```

이후 Discover 탭에서 `setup`을 검색합니다.

확인할 내용:

- 플러그인 이름이 `claude-code-setup`인지
    
- 공식 마켓플레이스에 등록된 플러그인인지
    
- 설치할 플러그인의 설명과 제공 기능
    

### **4.4 프로젝트 범위로 설치**

예를 들어 A를 선택했다면 다음과 같이 실행합니다.

```
cd Demo

claude plugin install claude-code-setup@claude-plugins-official --scope project
```

설치 후 예상되는 설정 파일:

```
Demo/
├── .claude/
│   └── settings.json
├── demo_next/
└── demo_langgraph/
```

`settings.json`에는 플러그인 활성화 설정인 `enabledPlugins`가 등록됩니다.

## **5. 설치 후 확인 사항**

|확인 항목|확인 방법|
|---|---|
|설정 파일 생성|`.claude/settings.json`|
|플러그인 활성화|`enabledPlugins`|
|설치 여부|`claude plugin list`|
|UI 확인|`/plugin` → Installed|
|기능 확인|플러그인이 제공하는 명령 및 Skill 확인|

## **6. 설치 취소 및 제거 방법**

설치한 플러그인을 제거하려면 다음 명령을 실행합니다.

```
claude plugin uninstall claude-code-setup@claude-plugins-official --scope project
```

제거 후에도 설정이 남아 있다면 `.claude/settings.json`에서 해당 플러그인의 `enabledPlugins` 항목을 확인합니다.

공식 마켓플레이스까지 제거하려면 별도로 다음 명령을 실행합니다.

```
claude plugin marketplace remove claude-plugins-official
```

마켓플레이스 제거는 해당 카탈로그를 등록 해제하는 것이며, 다른 플러그인의 설치 상태까지 별도로 정리하는 작업은 아닙니다.

## **7. 최종 설치 진행 순서**

실제 실행 순서를 요약하면 다음과 같습니다.

|순서|작업|실행 여부|
|---|---|---|
|1|설치 위치 결정 (A/B/C)|결정 필요|
|2|공식 마켓플레이스 등록|대기|
|3|마켓플레이스 등록 확인|대기|
|4|Discover에서 플러그인 이름 확인|대기|
|5|선택한 폴더에서 플러그인 설치|대기|
|6|설정 파일 및 활성화 확인|대기|
|7|새 세션에서 플러그인 기능 확인|대기|

**현재는 아무것도 실행하지 않은 상태이므로, 우선 설치 위치만 결정하면 됩니다.**

**어느 위치에 설치할까요?**

**A. Demo 루트 (추천)**

프론트엔드와 백엔드 공통 적용

**B. demo****_****next/**

프론트엔드 전용

**C. demo****_****langgraph/**

백엔드 전용

설치 위치 결정