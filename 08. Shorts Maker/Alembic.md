
Alembic은 DB 테이블 구조의 변경 이력을 버전 파일로 남기고, 기존 DB에 그 변경을 순서대로 적용하는 도구입니다. 이 프로젝트에서 도입한 목적은 네 가지입니다.

**1. 데이터를 지키면서 테이블 구조 바꾸기**
- SQLAlchemy의 `Base.metadata.create_all()`은 없는 테이블만 새로 만듭니다. 이미 있는 테이블에 열을 더하지는 않습니다.
- 예를 들어 나중에 `projects` 테이블에 열을 하나 더하면, `create_all`만으로는 기존 `outputs/app.sqlite`에 그 열이 생기지 않아 코드가 실패합니다.
- Alembic은 변경마다 파일을 남깁니다(`migrations/versions/0001_projects.py` → 0002 → 0003 …). `uv run alembic upgrade head`가 아직 적용하지 않은 파일만 순서대로 적용하므로 데이터가 그대로 남습니다.

**2. PostgreSQL 이전 준비**
- 같은 마이그레이션 파일로 SQLite와 PostgreSQL 양쪽에 같은 테이블을 만듭니다.
- PG로 옮길 때 `SHORTS_DATABASE_URL`을 PG로 바꾸고 `alembic upgrade head`를 실행하면 같은 구조가 만들어집니다. DDL을 따로 쓰지 않아도 됩니다.
- 참고하라고 주신 SQLAlchemy 2 + Alembic CRUD 예제와 같은 방식입니다.

**3. DB가 어느 버전인지 기록하고 확인하기**
- Alembic은 DB 안의 `alembic_version` 테이블에 지금 버전을 적어 둡니다.
- 서버가 시작할 때 `shared/db.py`의 `ensure_schema_current`가 이 값을 최신 마이그레이션 파일과 비교합니다. DB가 뒤처져 있으면 "`alembic upgrade head`를 실행하세요"라는 안내와 함께 시작하지 않습니다. 코드와 테이블이 맞지 않은 채 반쯤 망가진 상태로 도는 일을 막습니다.
- `server_run.sh`가 서버를 띄우기 전에 `alembic upgrade head`를 실행하므로, 보통은 직접 돌릴 필요가 없습니다.

**4. 마이그레이션 파일을 빠뜨린 모델 변경 잡기**
- `tests/test_migrations.py`가 `alembic check`를 실행합니다. 모델(`sql_models.py`)만 고치고 마이그레이션 파일을 빠뜨리면 테스트가 실패합니다.

**앞으로 테이블 구조를 바꾸는 순서** (`README.md`에도 있습니다)
1. `sql_models.py`의 모델을 고칩니다.
2. `uv run alembic revision --autogenerate -m "설명"`으로 마이그레이션 파일을 자동으로 만듭니다.
3. 만들어진 파일을 읽고 확인합니다.
4. `uv run alembic upgrade head`를 실행합니다.

한 번 적용한 마이그레이션 파일은 고치지 말고 새 파일을 만드세요.

앞서 드린 질문은 아직 남아 있습니다. 실제 데이터 가져오기(백업 → `alembic upgrade head` → `db import-json`)를 실행할까요?