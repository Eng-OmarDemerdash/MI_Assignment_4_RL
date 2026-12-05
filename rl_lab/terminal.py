"""Readable output without treating student data as Rich markup."""

import os
import sys

from questionary import Choice, Style, select
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


console = Console(highlight=False)
STYLE = Style([("pointer", "fg:cyan bold"), ("highlighted", "fg:cyan bold"), ("answer", "fg:cyan")])
STYLES = {"PASS": "green", "TIME LIMIT": "yellow", "NOT IMPLEMENTED": "yellow",
          "WRONG ANSWER": "red", "RUNTIME ERROR": "red"}


def verdict(status):
    return Text(status, style=STYLES.get(status, "white"))


def notice(message, title="Reinforcement Learning", style="cyan"):
    console.print(Panel(Text(str(message)), title=Text(title), border_style=style))


def show_table(headers, rows, title=None):
    table = Table(title=Text(title) if title else None, header_style="bold cyan", border_style="dim",
                  box=box.SIMPLE, padding=(0, 1))
    for header in headers:
        table.add_column(header, overflow="fold")
    for row in rows:
        table.add_row(*(value if isinstance(value, Text) else Text(str(value)) for value in row))
    console.print(table)


def show_checks(rows, *, detailed=False):
    failed = [row for row in rows if row[1] != "PASS"]
    displayed = rows if detailed or len(rows) == 1 else failed
    if displayed:
        show_table(("Check", "Result", "Details"),
                   [(key, verdict(status), detail) for key, status, detail in displayed])
    passed = len(rows) - len(failed)
    console.print(Text(f"{passed}/{len(rows)} checks passed", style="bold green" if not failed else "bold yellow"))
    return failed


def choose(title, labels, plain=False, back="Back"):
    if not plain and sys.stdin.isatty() and console.is_terminal and os.environ.get("TERM") != "dumb":
        try:
            items = [Choice(label, value=index) for index, label in enumerate(labels)] + [Choice(back, value=-1)]
            answer = select(title, choices=items, use_shortcuts=False, style=STYLE,
                            instruction="↑/↓ and Enter").unsafe_ask()
            return None if answer == -1 else answer
        except (OSError, NotImplementedError):
            notice("Arrow-key input is unavailable here. Switching to numbered input.", style="yellow")
    while True:
        console.print(Text(title, style="bold cyan"))
        for index, label in enumerate(labels, 1):
            console.print(Text(f"  {index}  {label}"))
        console.print(Text(f"  0  {back}", style="dim"))
        value = input("Select: ").strip()
        if value == "0":
            return None
        if value.isdecimal() and len(value) < 8 and 1 <= int(value) <= len(labels):
            return int(value) - 1
        console.print("Enter a listed number.", style="yellow")
