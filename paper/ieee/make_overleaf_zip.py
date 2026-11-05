"""Bundle the files the manuscript actually uses into an Overleaf-ready zip (compile with pdfLaTeX)."""
import os, re, zipfile

os.chdir(os.path.dirname(os.path.abspath(__file__)))
src = "".join(open(f, encoding="utf8").read() for f in ("main.tex", "sec_front.tex", "sec_results.tex"))
need = {"main.tex", "sec_front.tex", "sec_results.tex", "IEEEtran.cls"}
need |= set(re.findall(r"includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", src))
need |= {n if n.endswith(".tex") else n + ".tex" for n in re.findall(r"\\input\{([^}]*)\}", src)}
missing = [n for n in need if not os.path.exists(n)]
assert not missing, missing
readme = ("Compile with pdfLaTeX (Overleaf: set the main document to main.tex; compiler = pdfLaTeX; TeX Live current).\n"
          "No BibTeX step is needed (the bibliography is inline).\n"
          "The class file is the official IEEEtran.cls supplied with the conference template.\n"
          "Double-blind version: the author block reads 'Anonymous Author(s)'.\n")
out = "overleaf_submission_source.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for n in sorted(need):
        z.write(n)
    z.writestr("README_COMPILE.txt", readme)
print("wrote", out, "with", sorted(need))
