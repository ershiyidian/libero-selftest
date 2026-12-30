"""A source-only handoff, with all implementation/test/config/document files."""
from pathlib import Path
import os
import zipfile


def export_code(output):
    root, target = Path.cwd(), Path(output).resolve()
    if target.exists():
        raise FileExistsError(target)
    roots = [root / name for name in ("src", "tests", "configs", "scripts", "docs", "reference", "tools", "requirements")]
    selected = [p for p in root.iterdir() if p.is_file() and
                (p.suffix in (".md", ".py", ".toml", ".txt", ".csv", ".json") or p.name == "LICENSE")]
    for directory in roots:
        if directory.is_dir():
            selected.extend(p for p in directory.rglob("*") if p.is_file()
                            and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts)
    selected = sorted(set(selected))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in selected:
                archive.write(path, path.relative_to(root).as_posix())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(target), "files": len(selected), "bytes": target.stat().st_size,
            "scope": "Complete source, tests, configs, scripts and documents; external repos, weights and raw datasets remain on server"}
