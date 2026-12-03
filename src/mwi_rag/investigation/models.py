"""Task contracts shared by local and hosted planners."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..retrieval.common import utc_window
from ..retrieval.log_query import FILTER_FIELDS, GROUP_FIELDS
from ..retrieval.sql_plan import SQLPlan


TextSource = Literal["document", "attachment", "email", "slack"]
TASK_ID = re.compile(r"[a-z][a-z0-9_-]{0,47}\Z")
FIELD = re.compile(r"[a-zA-Z][a-zA-Z0-9_.]{0,79}\Z")


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Binding(Contract):
    task: str
    field: str
    prefix: str = Field(pattern=r"^[A-Z]{1,12}-$")
    limit: int = Field(default=2, ge=1, le=4)


class Task(Contract):
    id: str
    tool: Literal["sql", "text", "logs"]
    expected: str = Field(min_length=1, max_length=300)
    depends_on: list[str] = Field(default_factory=list, max_length=8)
    query: str | None = Field(default=None, max_length=12000)
    sources: list[TextSource] = Field(default_factory=list, max_length=4)
    text_mode: Literal["hybrid", "dense", "sparse", "exact"] | None = None
    sql_plan: SQLPlan | None = None
    log_filters: dict[str, str] = Field(default_factory=dict, max_length=12)
    log_id: str | None = None
    group_by: str | None = None
    sum_amounts: bool = False
    binding: Binding | None = None
    lookup_column: str | None = None
    use_window: bool = False
    limit: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def validate_route(self):
        if not TASK_ID.fullmatch(self.id):
            raise ValueError("Task IDs use lowercase letters, numbers, underscores, or hyphens.")
        if self.binding and (
            self.binding.task not in self.depends_on or not FIELD.fullmatch(self.binding.field)
        ):
            raise ValueError("A binding must name a declared dependency and a simple field.")
        if self.tool != "text" and (self.sources or self.text_mode):
            raise ValueError("Text source filters and search mode apply to the text tool.")
        if self.tool != "sql" and self.sql_plan:
            raise ValueError("Declare SQL plans only for the SQL tool.")
        if self.tool != "logs" and (self.log_filters or self.log_id or self.group_by or self.sum_amounts):
            raise ValueError("Log filters and aggregations apply to the log tool.")
        if self.tool == "text" and (not self.query and not self.binding or self.lookup_column):
            raise ValueError("A text task needs a query or binding.")
        if self.tool == "sql":
            if bool(self.query) == bool(self.sql_plan):
                raise ValueError("A SQL task needs one question or a structured SQL plan.")
            if self.binding and (not self.lookup_column or not self.sql_plan):
                raise ValueError("A bound SQL task needs a lookup column and structured plan.")
            if self.use_window:
                raise ValueError("Apply source-specific SQL date predicates in sql_plan.where.")
        if self.tool == "logs":
            if set(self.log_filters) - FILTER_FIELDS or self.group_by not in (None, *GROUP_FIELDS):
                raise ValueError("Use a supported log filter or group field.")
            if self.query or (self.lookup_column and self.lookup_column not in FILTER_FIELDS):
                raise ValueError("Log tasks use typed filters and identifiers.")
            if self.binding and self.lookup_column in self.log_filters:
                raise ValueError("A log binding cannot replace a fixed filter.")
            if self.binding and not self.lookup_column and self.log_id:
                raise ValueError("A log binding cannot replace a fixed identifier.")
        if self.lookup_column and not self.binding:
            raise ValueError("A lookup column requires a binding.")
        return self


class Plan(Contract):
    objective: str = Field(min_length=1, max_length=12000)
    start: str | None = None
    end: str | None = None
    tasks: list[Task] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def validate_dependencies(self):
        utc_window(self.start, self.end)
        seen = set()
        for task in self.tasks:
            if task.id in seen or any(dep not in seen for dep in task.depends_on):
                raise ValueError("Use unique task IDs and place each dependency before its dependent task.")
            seen.add(task.id)
        return self
