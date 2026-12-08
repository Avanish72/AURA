from alembic import context

from database.connection import database_url, get_engine
from database.models import Base

target_metadata = Base.metadata


def run() -> None:
    engine = get_engine(database_url())
    with engine.connect() as conn:
        context.configure(connection=conn, target_metadata=target_metadata, render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()


run()
