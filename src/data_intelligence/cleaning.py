"""Non-destructive cleaning. Every operation returns a NEW DataFrame and is written to a log."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd


@dataclass
class CleaningLog:
    entries: list[dict] = field(default_factory=list)

    def record(self, operation: str, **details) -> None:
        self.entries.append(
            {"timestamp": datetime.now(timezone.utc).isoformat(), "operation": operation, **details}
        )


def drop_duplicates_logged(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    before = len(df)
    out = df.drop_duplicates(keep="first").copy()
    log.record("drop_duplicates", rows_before=before, rows_after=len(out), rows_removed=before - len(out))
    return out


def drop_columns_logged(df: pd.DataFrame, columns: list[str], reason: str, log: CleaningLog) -> pd.DataFrame:
    out = df.drop(columns=columns).copy()
    log.record("drop_columns", columns=columns, reason=reason)
    return out
