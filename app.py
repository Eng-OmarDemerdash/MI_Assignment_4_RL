"""Student menu and command-line shortcuts."""

import argparse
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import sleep
import webbrowser
from rich.live import Live
from rich.text import Text

from rl_lab.checks import PUBLIC, collect
from rl_lab.contracts import ALGORITHMS
from rl_lab.experiment import TrackingError, TrackingMode
from rl_lab.heatmap import learned_grid
from rl_lab.packaging import package, results_files, save_members
from rl_lab.terminal import choose, console, notice, show_checks, show_table


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
SUBMISSION = ROOT / "submission"
WALKTHROUGH = ROOT / "walkthrough" / "index.html"


def run_checks(keys: Iterable[str], *, detailed: bool = False) -> list[tuple[str, str, str]]:
    rows = collect(["-m", "rl_lab.checks"], keys, SUBMISSION, cwd=ROOT)
    show_checks(rows, detailed=detailed)
    return rows


def checks_menu(plain: bool) -> None:
    keys = list(PUBLIC)
    latest = {row[0]: row for row in run_checks(keys)}
    while True:
        action = choose("Public check results", ["Re-run all checks", "Re-run failures", "Run one check"], plain)
        if action is None:
            return
        if action == 1:
            retry = [key for key, status, _ in latest.values() if status != "PASS"]
            if not retry:
                notice("All public checks already pass.")
                continue
        elif action == 2:
            selected = choose("Select a check", keys, plain)
            if selected is None:
                continue
            retry = [keys[selected]]
        else:
            retry = keys
        latest.update((row[0], row) for row in run_checks(retry))


def open_file(path: Path | None, title: str) -> None:
    if path is None:
        notice("Run a comparison to generate your report.", title)
        return
    notice(path, title)
    webbrowser.open(path.resolve().as_uri())


def latest_report() -> Path | None:
    return max((OUTPUT / "experiments").glob("*/report.html"), key=lambda path: path.stat().st_mtime, default=None)


def plan() -> Path:
    from rl_lab.planning import shaping_results, student_plans
    from rl_lab.report import write_report

    plans = student_plans()
    OUTPUT.mkdir(exist_ok=True)
    report = OUTPUT / "planning.html"
    write_report(report, plans=plans, shaping=shaping_results())
    return report


def _ascii_terminal() -> bool:
    return not console.encoding.lower().replace("-", "").startswith("utf")


def experiment(quick: bool = False, mode: TrackingMode = "offline", *, watch: bool = True) -> Path:
    from rl_lab.experiment import compare
    from rl_lab.planning import shaping_results, student_plans

    try:
        plans = student_plans()
    except Exception as error:
        plans = None
        notice(f"Continuing with training. Run Planning and shaping after fixing this issue.\n{type(error).__name__}: {error}",
               "Planning report", "yellow")

    shaping = shaping_results()

    def train(progress, snapshot=None):
        return compare(OUTPUT / "experiments", quick=quick, mode=mode, progress=progress,
                       plans=plans, shaping=shaping, on_snapshot=snapshot)

    interactive = console.is_interactive and console.is_terminal and not console.is_dumb_terminal
    if watch and interactive:
        with Live(console=console, auto_refresh=False, transient=True) as live:
            def update(algorithm, seed, episode, total, q):
                name = "Q-learning" if algorithm == "q-learning" else "SARSA"
                title = f"{name} · seed {seed} · episode {episode}/{total}"
                live.update(learned_grid(q, title, ascii_only=_ascii_terminal()), refresh=True)
                sleep(0.12 if episode == total else 0.06)

            report, results = train(lambda message: live.update(Text(message), refresh=True),
                                    update)
    elif interactive:
        with console.status("Preparing comparison") as status:
            report, results = train(status.update)
    else:
        report, results = train(lambda message: console.print(message, style="cyan"))
    summary = []
    for name in ALGORITHMS:
        rows = [row for algorithm, _, row in results if algorithm == name]
        summary.append(("Q-learning" if name == "q-learning" else "SARSA",
                        f"{mean(row['evaluation_success_rate'] for row in rows):.1%}",
                        f"{mean(row['evaluation_mean_return'] for row in rows):+.2f}"))
    show_table(("Agent", "Delivered", "Mean return"), summary, "Greedy evaluation")
    console.print(Text(f"Report: {report}", style="dim"))
    return report


def experiments_menu(plain: bool) -> None:
    options = ["Run comparison", "Open report", "Planning and shaping"]
    while (selection := choose("Experiments", options, plain)) is not None:
        try:
            # A fresh command sees saved edits even when this menu stays open.
            if selection == 0:
                subprocess.run([sys.executable, str(ROOT / "app.py"), "compare", "--open"], cwd=ROOT)
            elif selection == 1:
                open_file(latest_report(), "Comparison report")
            else:
                subprocess.run([sys.executable, str(ROOT / "app.py"), "plan"], cwd=ROOT)
        except Exception as error:
            show_error(error)


def show_error(error: Exception) -> None:
    if isinstance(error, NotImplementedError):
        notice(str(error), "Finish the starter function first", "yellow")
    elif isinstance(error, TrackingError):
        notice(f"{error}\nRun uv run --locked app.py compare --quick --local-report to test the workflow without W&B.",
               "W&B could not start", "yellow")
    else:
        notice(f"{type(error).__name__}: {error}", "Could not complete the action", "red")


def submit(report: Path | None = None) -> None:
    if report is None:
        candidates = sorted((OUTPUT / "experiments").glob("*/report.html"),
                            key=lambda path: path.stat().st_mtime, reverse=True)
        for candidate in candidates:
            try:
                results_files(candidate)
            except ValueError:
                continue
            report = candidate
            break
    if report is None:
        raise ValueError("Run the full comparison with W&B before building your ZIP.")
    notice(package(SUBMISSION, OUTPUT / "submissions", report.resolve(), ROOT / "bonus_submission"),
           "Submission ZIP")


def submit_menu(plain: bool) -> None:
    options = ["Enter member details", "Build ZIP with W&B results"]
    while (action := choose("Submit", options, plain)) is not None:
        try:
            if action == 0:
                count = choose("How many students?", ["One student", "Two students"], plain)
                if count is not None:
                    members = [{"name": input(f"Student {index} full name: ").strip(),
                                "id": input(f"Student {index} ID: ").strip()} for index in range(1, count + 2)]
                    save_members(SUBMISSION, members)
                    notice("Member details saved.")
            else:
                submit()
        except (OSError, SyntaxError, TypeError, ValueError) as error:
            show_error(error)


def menu(plain: bool) -> None:
    options = ["Guide", "Check code", "Experiments", "Submit"]
    while (index := choose("CMPS402 · Reinforcement Learning", options, plain, back="Exit")) is not None:
        if index == 0:
            while (item := choose("Guide", ["Instructions", "Interactive walkthrough"], plain)) is not None:
                if item == 0:
                    open_file(ROOT / "Instructions.html", "Instructions")
                else:
                    open_file(WALKTHROUGH, "Delivery maze walkthrough")
        elif index == 1:
            checks_menu(plain)
        elif index == 2:
            experiments_menu(plain)
        else:
            submit_menu(plain)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain-menu", action="store_true", help="Use numbered input.")
    commands = parser.add_subparsers(dest="command")
    checker = commands.add_parser("check", help="Run public checks.")
    checker.add_argument("--case", choices=PUBLIC)
    checker.add_argument("--details", action="store_true", help="List every check result.")
    trainer = commands.add_parser("compare", help="Train and evaluate both agents.")
    trainer.add_argument("--quick", action="store_true", help="Run a short smoke experiment.")
    trainer.add_argument("--open", action="store_true", help="Open the report after the comparison finishes.")
    trainer.add_argument("--watch", action=argparse.BooleanOptionalAction, default=True,
                         help="Show the live heatmap while training in a terminal (default: on).")
    trainer.add_argument("--local-report", action="store_const", dest="mode", const="disabled", default="offline",
                         help="Generate a local report without logging W&B run files.")
    commands.add_parser("report", help="Open the latest comparison report.")
    commands.add_parser("walkthrough", help="Open the interactive walkthrough.")
    commands.add_parser("plan", help="Compute your planning and shaping report.")
    archive = commands.add_parser("submit", help="Build the submission ZIP with experiment results.")
    archive.add_argument("--report", type=Path, help="Use a specific full-comparison report.")
    args = parser.parse_args()
    try:
        if args.command == "check":
            rows = run_checks([args.case] if args.case else PUBLIC, detailed=args.details)
            return int(any(status != "PASS" for _, status, _ in rows))
        if args.command == "compare":
            report = experiment(args.quick, args.mode, watch=args.watch)
            if args.open:
                webbrowser.open(report.as_uri() + "#results")
        elif args.command == "report":
            open_file(latest_report(), "Comparison report")
        elif args.command == "walkthrough":
            open_file(WALKTHROUGH, "Delivery maze walkthrough")
        elif args.command == "plan":
            open_file(plan(), "Your planning and shaping report")
        elif args.command == "submit":
            submit(args.report)
        else:
            menu(args.plain_menu)
    except (EOFError, KeyboardInterrupt):
        return 130
    except Exception as error:
        show_error(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
