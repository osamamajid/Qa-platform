import os
from alembic import context
from sqlalchemy import create_engine
from app.models import Base

url = context.config.get_main_option("sqlalchemy.url") or os.environ["DATABASE_URL"]


def run():
    if context.is_offline_mode():
        context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    with create_engine(url).connect() as conn:
        context.configure(connection=conn, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()


run()
