"""Явный шаг обновления БД перед запуском API с FEMCORE_MIGRATE=check."""
import os

from .core import Db

if __name__ == "__main__":
    os.environ["FEMCORE_MIGRATE"] = "auto"
    Db(os.environ["FEMCORE_DB"]).close()
