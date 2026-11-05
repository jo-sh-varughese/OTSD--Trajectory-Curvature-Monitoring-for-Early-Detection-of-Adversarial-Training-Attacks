"""Build paper/supplementary/otsd_innovation_supplementary.zip (code, tests, recorded streams,
result JSON, decision log, manuscript sources). Excludes datasets, caches and temp files."""
import os, zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "paper", "supplementary", "otsd_innovation_supplementary.zip")
INCLUDE_DIRS = ["src", "scripts", "tests", "streams", "results", "configs", os.path.join("paper", "ieee")]
INCLUDE_FILES = ["README.md", "requirements.txt", "pyproject.toml", "LICENSE"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git"}
SKIP_EXT = {".pyc", ".png"}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
n = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in INCLUDE_FILES:
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            z.write(p, f); n += 1
    for d in INCLUDE_DIRS:
        for dp, dn, fn in os.walk(os.path.join(ROOT, d)):
            dn[:] = [x for x in dn if x not in SKIP_DIRS]
            for f in fn:
                if os.path.splitext(f)[1] in SKIP_EXT or f.endswith(".flag"):
                    continue
                full = os.path.join(dp, f)
                z.write(full, os.path.relpath(full, ROOT)); n += 1
print(f"{n} files -> {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
