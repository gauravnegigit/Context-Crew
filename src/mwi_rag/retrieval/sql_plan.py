"""Compile a constrained query plan to parameterized SQLite and row lineage."""

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,62}\Z")
Scalar = str | int | float | bool


class PlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Projection(PlanModel):
    column: str
    alias: str
    aggregate: Literal["count", "sum", "avg", "min", "max"] | None = None
    distinct: bool = False


class Predicate(PlanModel):
    column: str
    op: Literal["=", "!=", "<", "<=", ">", ">=", "in", "like", "is_null", "not_null"]
    value: Scalar | list[Scalar] | None = None


class Join(PlanModel):
    table: str
    alias: str | None = None
    on: list[str] = Field(min_length=2, max_length=2)
    kind: Literal["inner", "left"] = "inner"


class Sort(PlanModel):
    column: str
    direction: Literal["asc", "desc"] = "asc"


class SQLPlan(PlanModel):
    table: str = Field(alias="from")
    select: list[Projection] = Field(min_length=1, max_length=24)
    joins: list[Join] = Field(default_factory=list, max_length=5)
    where: list[Predicate] = Field(default_factory=list, max_length=24)
    group_by: list[str] = Field(default_factory=list, max_length=8)
    order_by: list[Sort] = Field(default_factory=list, max_length=8)
    limit: int | None = Field(default=None, ge=1, le=500)


@dataclass(frozen=True)
class CompiledQuery:
    sql: str
    parameters: list
    columns: list[str]
    tables: list[str]
    aggregated: bool


def _quote(name: str) -> str:
    if not NAME.fullmatch(name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return f'"{name}"'


def _resolve(reference: str, aliases: dict[str, str], schema: dict) -> tuple[str, str, str]:
    alias, separator, column = reference.partition(".")
    if (
        not separator or alias not in aliases
        or column not in {item["name"] for item in schema[aliases[alias]]["columns"]}
    ):
        raise ValueError(f"Unknown qualified source column: {reference!r}")
    return alias, aliases[alias], column


def _column(reference: str, aliases: dict[str, str], schema: dict) -> str:
    alias, _, column = _resolve(reference, aliases, schema)
    return f"{_quote(alias)}.{_quote(column)}"


def _joinable(first, second, schema: dict) -> bool:
    for source, target in ((first, second), (second, first)):
        _, table, column = source
        _, target_table, target_column = target
        keys = schema[table]["foreign_keys"] + schema[table].get("logical_foreign_keys", [])
        if any(
            (edge["column"], edge["target_table"], edge["target_column"])
            == (column, target_table, target_column) for edge in keys
        ):
            return True
    return False


def _where(predicate: Predicate, column: str, parameters: list) -> str:
    if predicate.op in ("is_null", "not_null"):
        if predicate.value is not None:
            raise ValueError("Null predicates do not take a value.")
        return column + (" IS NULL" if predicate.op == "is_null" else " IS NOT NULL")
    if predicate.op == "in":
        if not isinstance(predicate.value, list) or not 1 <= len(predicate.value) <= 500:
            raise ValueError("An IN filter needs between 1 and 500 values.")
        parameters.extend(predicate.value)
        marks = ",".join("?" for _ in predicate.value)
        return f"{column} IN ({marks})"
    if predicate.value is None or isinstance(predicate.value, list):
        raise ValueError("A comparison needs one non-null scalar value.")
    parameters.append(predicate.value)
    return f"{column} {predicate.op.upper()} ?"


def compile_plan(plan: SQLPlan, schema: dict) -> CompiledQuery:
    if plan.table not in schema:
        raise ValueError(f"Unknown source table: {plan.table!r}")
    aliases = {plan.table: plan.table}
    relation = " FROM " + _quote(plan.table)
    for join in plan.joins:
        alias = join.alias or join.table
        if join.table not in schema or alias in aliases:
            raise ValueError("Join needs a known table and a unique alias.")
        aliases[alias] = join.table
        first, second = (_resolve(ref, aliases, schema) for ref in join.on)
        if (first[0] == alias) == (second[0] == alias) or not _joinable(first, second, schema):
            raise ValueError("Join must follow a known foreign-key relationship.")
        left, right = (_column(ref, aliases, schema) for ref in join.on)
        relation += f" {join.kind.upper()} JOIN {_quote(join.table)} AS {_quote(alias)} ON {left} = {right}"
    aggregate = bool(plan.group_by or any(item.aggregate for item in plan.select))
    selected, columns = [], []
    for item in plan.select:
        if item.alias in columns:
            raise ValueError("Projection aliases must be unique.")
        alias = _quote(item.alias)
        if item.column == "*":
            if item.aggregate != "count" or item.distinct:
                raise ValueError("Use '*' only with count and without distinct.")
            value = "*"
        else:
            value = _column(item.column, aliases, schema)
        if item.aggregate:
            if item.distinct and item.aggregate != "count":
                raise ValueError("Distinct applies to count in this tool.")
            if item.aggregate in ("sum", "avg"):
                _, table, name = _resolve(item.column, aliases, schema)
                declared = next(c["type"] for c in schema[table]["columns"] if c["name"] == name)
                if declared.upper() not in ("INTEGER", "REAL", "NUMERIC", "FLOAT", "DOUBLE", "DECIMAL"):
                    raise ValueError("Sum and average require a numeric source column.")
            distinct = "DISTINCT " if item.distinct else ""
            if item.aggregate in ("sum", "avg") and item.column.endswith("_inr"):
                # Work in paise for the aggregation, then return INR.
                value = f"{item.aggregate.upper()}(CAST(ROUND({value} * 100) AS INTEGER)) / 100.0"
            else:
                value = f"{item.aggregate.upper()}({distinct}{value})"
        else:
            if item.distinct or (aggregate and item.column not in plan.group_by):
                raise ValueError("Group each nonaggregate projection explicitly.")
        selected.append(f"{value} AS {alias}")
        columns.append(item.alias)
    keys = []
    for alias, table in aliases.items():
        key, = (column["name"] for column in schema[table]["columns"] if column["primary_key_position"])
        keys.append(f"{_quote(alias)}.{_quote(key)}")
    if aggregate:
        selected.extend(f"json_group_array(DISTINCT {key})" for key in keys)
    else:
        selected.extend(keys)
    parameters: list = []
    if plan.where:
        relation += " WHERE " + " AND ".join(
            _where(predicate, _column(predicate.column, aliases, schema), parameters)
            for predicate in plan.where
        )
    group = [_column(value, aliases, schema) for value in plan.group_by]
    if group:
        relation += " GROUP BY " + ", ".join(group)
    if plan.order_by:
        order = []
        for item in plan.order_by:
            if item.column not in columns:
                raise ValueError("Order by a projected alias.")
            order.append(f"{_quote(item.column)} {item.direction.upper()}")
        relation += " ORDER BY " + ", ".join(order)
    elif group or not aggregate:
        relation += " ORDER BY " + ", ".join(group or keys)
    return CompiledQuery(
        "SELECT " + ", ".join(selected) + relation, parameters, columns,
        list(aliases.values()), aggregate,
    )
