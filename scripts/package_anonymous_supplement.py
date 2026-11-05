"""Build paper/supplementary/anonymous_supplement.zip for double-blind review.
Includes code, tests, recorded streams, result JSON, decision log and the final manuscript sources;
excludes old drafts, licence/README files and anything containing identifying strings."""
import os, re, zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "paper", "supplementary", "anonymous_supplement.zip")
DIRS = ["src", "scripts", "tests", "streams", "results", "configs"]
PAPER = ["main.tex", "sec_front.tex", "sec_results.tex", "make_tables.py", "figs_v2.py", "figs_v3.py", "main.pdf",
         "IEEEtran.cls", "tab_syn.tex", "tab_fa.tex", "tab_power.tex", "fig_pipeline2.pdf", "fig_mechanism.pdf",
         "fig_signature.pdf", "fig_eval_arch.pdf", "fig_fa_bars.pdf", "build_preview.py", "make_overleaf_zip.py",
         "numbers.tex", "tab_power2.tex", "make_power_numbers.py", "figs_v4.py"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git"}
SKIP_EXT = {".pyc", ".png", ".flag"}
IDENT = re.compile(rb"Varughese|Baselios|mbcet|Johan|b23cs|F:[/\\]new updated|Users[/\\]Johan", re.I)

added, dropped = 0, []
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    def add(full, rel):
        global added
        data = open(full, "rb").read()
        if IDENT.search(data):
            dropped.append(rel); return
        z.writestr(rel, data); added += 1
    for d in DIRS:
        for dp, dn, fn in os.walk(os.path.join(ROOT, d)):
            dn[:] = [x for x in dn if x not in SKIP_DIRS]
            for f in fn:
                if os.path.splitext(f)[1] in SKIP_EXT:
                    continue
                full = os.path.join(dp, f); add(full, os.path.relpath(full, ROOT))
    for f in PAPER:
        full = os.path.join(ROOT, "paper", "ieee", f)
        if os.path.exists(full):
            add(full, os.path.join("paper", f))
print(f"{added} files added; {len(dropped)} dropped for identifying strings")
for r in dropped:
    print("  dropped:", r)
print("->", OUT, f"({os.path.getsize(OUT)/1e6:.1f} MB)")
