"""Compact Rich heatmaps for the delivery maze."""

from collections.abc import Sequence

from rich import box
from rich.console import Group
from rich.table import Table
from rich.text import Text

from .contracts import COLS, MAP, REWARDS
from .value_scale import DELIVERY_LIMIT, value_color

ARROWS = ("↑", "→", "↓", "←")
ASCII_ARROWS = ("U", "R", "D", "L")


def grid(values: Sequence[float], policy: Sequence[int | None], title: str, *, ascii_only: bool = False) -> Group:
    width = 7
    table = Table(box=box.ASCII if ascii_only else box.ROUNDED, padding=(0, 0), header_style="bold",
                  border_style="#81949e", show_lines=True, collapse_padding=True)
    table.add_column("", justify="center", width=3)
    for column in range(COLS):
        table.add_column(str(column), justify="center", width=width, no_wrap=True)
    arrows = ASCII_ARROWS if ascii_only else ARROWS
    for row, line in enumerate(MAP):
        cells = [Text(str(row), style="dim")]
        for col, tile in enumerate(line):
            state = row * COLS + col
            if tile == "#":
                top, bottom, fill, fg = "", "Wall", "#344650", "#ffffff"
            elif tile in REWARDS:
                top, bottom = f"{REWARDS[tile]:+g}", tile
                fill, fg = ("#166553" if tile == "G" else "#773b17"), "#ffffff"
            else:
                action = policy[state]
                glyph = arrows[action] if action is not None else "." if ascii_only else "·"
                top = f"{values[state]:+.1f}"
                bottom = f"S {glyph}" if tile == "S" else glyph
                fill, fg = value_color(values[state], DELIVERY_LIMIT)
            cells.append(Text(f"{top:^{width}}\n{bottom:^{width}}", style=f"bold {fg} on {fill}"))
        table.add_row(*cells)
    legend = Text()
    for value, name in ((-DELIVERY_LIMIT, " −25 "), (0, " 0 "), (DELIVERY_LIMIT, " +25 ")):
        fill, fg = value_color(value, DELIVERY_LIMIT)
        legend.append(name.replace("−", "-") if ascii_only else name, style=f"bold {fg} on {fill}")
        legend.append("  ")
    legend.append("G/X show entry rewards.", style="dim")
    return Group(Text(title, style="bold cyan"), table, legend)


def learned_grid(q: Sequence[Sequence[float]], title: str, *, ascii_only: bool = False) -> Group:
    values = [max(row) for row in q]
    policy = [row.index(best) if row.count(best) == 1 else None for row, best in zip(q, values, strict=True)]
    return grid(values, policy, title, ascii_only=ascii_only)
