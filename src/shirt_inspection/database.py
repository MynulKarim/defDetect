from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


class InspectionDatabase:
    """Read-only adapter for the project database.

    A production dataset can replace the sample database as long as it keeps
    the documented table/column contract or supplies an equivalent adapter.
    """

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        if not self.database_path.exists():
            raise FileNotFoundError(f"Database not found: {self.database_path}")

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with sqlite3.connect(self.database_path) as connection:
            return pd.read_sql_query(sql, connection, params=params)

    def images(self, views: list[str] | None = None) -> pd.DataFrame:
        query = "SELECT image_id, garment_id, view, file_path FROM images"
        if not views:
            return self.query(query)
        placeholders = ",".join("?" for _ in views)
        return self.query(f"{query} WHERE view IN ({placeholders})", tuple(views))

    def surface_defects(self) -> pd.DataFrame:
        return self.query("SELECT * FROM surface_defects")

    def landmarks(self) -> pd.DataFrame:
        return self.query("SELECT * FROM landmarks")

    def measurements(self) -> pd.DataFrame:
        return self.query("SELECT * FROM structural_measurements")

    def qc_decisions(self) -> pd.DataFrame:
        return self.query("SELECT * FROM qc_decisions")

