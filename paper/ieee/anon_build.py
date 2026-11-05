"""Anonymize main.tex (double-blind) and keep only cited bibliography entries."""
import re

s = open("main.tex", encoding="utf8").read()
a = s.index(r"\author{")
b = s.index(r"\maketitle")
s = (s[:a]
     + "\\author{\\IEEEauthorblockN{Anonymous Author(s)}\n"
     + "\\IEEEauthorblockA{\\textit{Affiliation withheld for double-blind review}}\n}\n\n"
     + s[b:])

body = (open("sec_front.tex", encoding="utf8").read() + open("sec_results.tex", encoding="utf8").read()
        + s[:s.index(r"\begin{thebibliography}")])
cited = set()
for m in re.finditer(r"\\cite\{([^}]*)\}", body):
    cited.update(k.strip() for k in m.group(1).split(","))

i = s.index(r"\begin{thebibliography}")
j = s.index(r"\end{thebibliography}")
items = re.split(r"(?=\\bibitem\{)", s[i:j])
key = lambda it: re.match(r"\\bibitem\{([^}]*)\}", it).group(1)
kept = [it for it in items[1:] if key(it) in cited]
missing = cited - {key(it) for it in items[1:]}
print("cited", len(cited), "kept", len(kept), "missing", missing)
s = s[:i] + items[0] + "".join(kept) + s[j:]
open("main.tex", "w", encoding="utf8").write(s)
