from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from mychat.memory.heat import ensure_sqlite_heat_columns


def test_preexisting_desktop_record_survives_app_upgrade_and_alembic(tmp_path, monkeypatch):
    path = (tmp_path / "old.db").as_posix()
    monkeypatch.setenv("MYCHAT_DATABASE_URL", f"sqlite+aiosqlite:///{path}")
    monkeypatch.setenv("MYCHAT_ENV", "test")
    config = Config("alembic.ini")
    command.upgrade(config, "0018_chat_response_contexts")
    engine = create_engine(f"sqlite:///{path}")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "INSERT INTO memories (id, kind, content, normalized_content, evidence, confidence, "
            "status, privacy, tier) VALUES "
            "('00000000000000000000000000000001','fact','Tea','tea','[]',1,'confirmed','cloud','long')"
        )
        ensure_sqlite_heat_columns(connection)
        ensure_sqlite_heat_columns(connection)
    command.upgrade(config, "head")
    with engine.connect() as connection:
        row = connection.exec_driver_sql("SELECT content, tier, recall_count, last_recalled_at FROM memories").one()
        assert tuple(row) == ("Tea", "long", 0, None)
        assert "ix_memory_recall" in {idx["name"] for idx in inspect(connection).get_indexes("memories")}
    engine.dispose()
