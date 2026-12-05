"""Package the team's code and experiment results."""

import ast
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


REQUIRED = {"environment.py", "agents.py", "training.py", "planning.py", "shaping.py", "student_info.py"}
RESULTS_LIMIT = 100 * 1024 * 1024
BONUS_SOURCE_SUFFIXES = {".ipynb", ".py"}
BONUS_GRAPH = "training-return.png"
BONUS_SUFFIXES = BONUS_SOURCE_SUFFIXES | {".wandb", ".md", ".mp4", ".png"}


def validate_members(members):
    if not isinstance(members, list) or len(members) not in (1, 2):
        raise ValueError("Enter one or two members in Submit > Enter member details, or set MEMBERS in student_info.py.")
    cleaned = []
    for member in members:
        if not isinstance(member, dict) or set(member) != {"name", "id"}:
            raise ValueError("Each member must have name and id fields.")
        name, identifier = member["name"], member["id"]
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
            raise ValueError("Enter each member's full name, up to 100 characters.")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", identifier):
            raise ValueError("Use an ID containing letters, digits, hyphens or underscores.")
        cleaned.append({"name": name.strip(), "id": identifier})
    if len({member["id"].casefold() for member in cleaned}) != len(cleaned):
        raise ValueError("Member IDs must be distinct.")
    return cleaned


def read_members(directory):
    source = (directory / "student_info.py").read_text(encoding="utf-8-sig")
    statements = [statement for statement in ast.parse(source).body if not (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)
    )]
    if len(statements) != 1:
        raise ValueError("Use a single literal MEMBERS assignment in student_info.py.")
    statement = statements[0]
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name) or statement.targets[0].id != "MEMBERS":
        raise ValueError("Use a single literal MEMBERS assignment in student_info.py.")
    return validate_members(ast.literal_eval(statement.value))


def save_members(directory, members):
    members = validate_members(members)
    (directory / "student_info.py").write_text("MEMBERS = " + repr(members) + "\n", encoding="utf-8")


def python_files(directory):
    directory = directory.resolve()
    paths = sorted(directory.rglob("*.py"))
    if not REQUIRED <= {path.name for path in paths if path.parent == directory}:
        raise ValueError("Include all six Python files from submission/, including planning.py and shaping.py.")
    if any(not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(directory) for path in paths):
        raise ValueError("Submission must contain ordinary Python files within submission/.")
    if len(paths) > 200 or sum(path.stat().st_size for path in paths) > 5 * 1024 * 1024:
        raise ValueError("Submission exceeds 200 files or 5 MiB.")
    return paths


def results_files(report: Path) -> list[tuple[Path, str]]:
    if not report.is_file():
        raise ValueError("Choose a completed full comparison report.")
    with report.open(encoding="utf-8") as stream:
        header = stream.read(64 * 1024)
        if 'data-report-kind="full"' not in header or 'data-assignment="delivery-maze"' not in header:
            raise ValueError("Choose a completed full comparison report for the delivery maze.")
    folder = report.parent.resolve()
    logs = sorted((folder / "wandb").rglob("run-*.wandb"))
    if len(logs) != 6:
        raise ValueError("A full comparison needs six W&B run files. Run the full comparison with offline W&B logging.")
    return [(report, "results/report.html"), *((path, f"results/wandb/{path.name}") for path in logs)]


def bonus_files(directory: Path) -> list[tuple[Path, str]]:
    if not directory.is_dir():
        return []
    paths = sorted(path for path in directory.rglob("*")
                   if path.is_file() and path.suffix.lower() in BONUS_SUFFIXES)
    if not paths:
        return []
    if not (any(path.suffix.lower() in BONUS_SOURCE_SUFFIXES for path in paths)
            and any(path.suffix.lower() == ".wandb" for path in paths)):
        raise ValueError("Put your bonus notebook or Python source and at least one .wandb file in bonus_submission/.")
    root = directory.resolve()
    return [(path, f"bonus_submission/{path.relative_to(root).as_posix()}") for path in paths]


def package(directory: Path, output: Path, report: Path, bonus: Path) -> Path:
    directory = directory.resolve()
    members = read_members(directory)
    parts = []
    for member in members:
        safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", member["name"])
        parts.append(("_".join(safe.split()).strip(" ._")[:60] or "Student") + "_" + member["id"])
    paths = python_files(directory)
    bonus = bonus.resolve()
    extra = results_files(report) + bonus_files(bonus)
    allowed = (report.parent.resolve(), bonus)
    if (len(extra) > 100 or len({name.casefold() for _, name in extra}) != len(extra)
        or any(path.is_symlink() or not path.is_file() or not any(path.resolve().is_relative_to(root) for root in allowed)
               or path.stat().st_size == 0 for path, _ in extra)
        or sum(path.stat().st_size for path, _ in extra) > RESULTS_LIMIT):
        raise ValueError("Use ordinary, distinct result files totaling at most 100 MiB.")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / ("__".join(parts) + ".zip")
    with NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in paths:
                archive.write(path, "submission/" + path.relative_to(directory).as_posix())
            for path, name in extra:
                archive.write(path, name)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
