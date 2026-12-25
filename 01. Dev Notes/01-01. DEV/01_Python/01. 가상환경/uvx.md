

Mac 환경에서 Python 패키지 관리 도구인 **uv와 Hugging Face CLI(hf), uvx의 관계 및 사용법**을 통합해서 정리하겠습니다.

특히 MLX 기반 Qwen 모델을 다운로드하고 로컬에서 실행하는 것을 기준으로 설명하겠습니다.

# **1. uv, uvx, hf의 관계**

먼저 각 도구의 역할을 이해하면 쉽습니다.

> **uv**

Python 패키지 관리자
Python 버전, 가상환경, 패키지 설치 등을 관리합니다.

> **uvx**

CLI 실행 도구
Python CLI 패키지를 임시 환경에서 실행합니다. `uv tool run`의 단축 명령입니다.

> **hf**

Hugging Face CLI
Hugging Face 모델 및 데이터셋을 검색하고 다운로드합니다.

이들의 관계는 다음과 같습니다.
```
uv
 ├── uvx
 │    └── huggingface_hub 패키지를 임시 환경에서 실행
 │         └── hf download
 │
 └── uv tool install
      └── huggingface_hub 영구 설치
           └── hf download
```

핵심은 `uvx`와 `hf`가 경쟁 관계가 아니라는 것입니다.
- `uvx`: CLI 도구를 실행하는 방법
- `hf`: 실제 Hugging Face 작업을 수행하는 CLI

# **2. uv 설치**

macOS에서는 Homebrew를 이용하면 됩니다.

```shell
brew install uv
```

설치 확인:
```shell
uv --version
uvx --version
```

`uvx`는 별도 설치가 필요한 프로그램이 아니라 uv에 포함되어 있습니다.

# **3. Hugging Face CLI 설치 및 실행**

크게 두 가지 방법이 있습니다.

## **방법 A. uvx로 실행 (임시 환경)**

별도로 Hugging Face CLI를 설치하지 않아도 됩니다.

```
uvx --from huggingface_hub hf --version
```

실행 구조는 다음과 같습니다.

```
uvx
 └── huggingface_hub 패키지 다운로드
      └── 임시 Python 환경 구성
           └── hf 명령 실행
```

모델을 한 번 다운로드하거나 CLI를 가끔 사용하는 경우 적합합니다.

## **방법 B. uv tool install (영구 설치)**

```shell
uv tool install huggingface_hub
```

설치 확인:

```shell
hf --version
```

이제부터는 `uvx`를 붙이지 않고 바로 `hf`를 사용할 수 있습니다.

|구분|uvx|uv tool install|
|---|---|---|
|패키지 설치|임시 환경|영구 환경|
|CLI 실행|`uvx ...`|`hf ...`|
|반복 사용|가능|편리|
|PATH 설정|일반적으로 불필요|필요할 수 있음|
|추천 용도|일회성 실행|지속적인 개발|

# **4. Hugging Face 모델 다운로드**

이제 실제로 Qwen 모델을 다운로드해 보겠습니다.

대상 모델:
`mlx-community/Qwen4-35B-A3B-4bit`

## **방법 A. uvx로 다운로드**

```shell
uvx --from huggingface_hub hf download \
  mlx-community/Qwen4-35B-A3B-4bit \
  --local-dir ~/models/Qwen4-35B-A3B-4bit
```

## **방법 B. hf로 다운로드**

앞서 `uv tool install huggingface_hub`를 실행했다면 다음과 같이 사용합니다.
```shell
hf download \
  mlx-community/Qwen4-35B-A3B-4bit \
  --local-dir ~/models/Qwen4-35B-A3B-4bit
```

두 명령어는 동일한 Hugging Face 다운로드 작업을 수행합니다.

**주의:** `mlx-community/Qwen4-35B-A3B-4bit`라는 모델 ID가 실제 Hugging Face 저장소에 존재하고 접근 가능한지는 별도로 확인해야 합니다.

# **5. 다운로드한 모델 확인**

```shell
ls -lh ~/models/Qwen4-35B-A3B-4bit
```

Hugging Face CLI에서 저장소 정보를 확인할 수도 있습니다.

```shell
hf repo info mlx-community/Qwen4-35B-A3B-4bit
```

# **6. MLX-LM 설치 및 모델 실행**

모델 다운로드와 추론은 서로 다른 작업입니다.
- `hf`: 모델 다운로드
- `mlx-lm`: 다운로드한 모델을 Apple Silicon에서 추론

별도의 가상환경을 사용하는 것을 권장합니다.

```shell
mkdir -p ~/projects/qwen
cd ~/projects/qwen

uv init
uv add mlx-lm
```

모델 실행:
```shell
uv run mlx_lm.chat \
  --model ~/models/Qwen4-35B-A3B-4bit
```

단, 모델 아키텍처가 설치된 MLX-LM 버전에서 지원되어야 합니다.

# **7. 최종 추천 명령어**

MacBook Pro M4 48GB 환경에서 로컬 AI 개발을 진행한다면 다음과 같이 구성하는 것을 추천합니다.

|순서|명령어|목적|
|---|---|---|
|1|`brew install uv`|uv 설치|
|2|`uv tool install huggingface_hub`|HF CLI 설치|
|3|`hf --version`|설치 확인|
|4|`hf download ...`|모델 다운로드|
|5|`uv init`|MLX 프로젝트 생성|
|6|`uv add mlx-lm`|MLX-LM 설치|
|7|`uv run mlx_lm.chat ...`|모델 추론|

**개인적으로 권장하는 사용 원칙은 다음과 같습니다.**

- `uvx`: ruff, hf 등 CLI를 일회성으로 실행할 때
    
- `uv tool install`: hf, claude 관련 CLI 등 지속적으로 사용할 개발 도구 설치 시
    
- `uv add`: LangChain, LangGraph, MLX-LM 등 프로젝트별 Python 라이브러리 관리 시

이렇게 구분하면 Python 프로젝트별 의존성 충돌을 줄이면서 개발 환경을 깔끔하게 관리할 수 있습니다.