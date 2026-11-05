"""Make preview.tex from main.tex: identical content, but with a Times-metric font injected so that
Tectonic (XeTeX, no pdfTeX/Times Type1 fonts) gives a realistic page count. main.tex itself stays a
plain IEEEtran/pdfLaTeX document and is what should be compiled on Overleaf for the submission PDF.
While real MNIST macros are absent from numbers.tex, placeholder macros (numbers_tmp_mn.tex) are included."""
import os

s = open("main.tex", encoding="utf8").read()
marker = r"\documentclass[conference]{IEEEtran}"
assert marker in s
inject = (marker + "\n"
          r"\usepackage{fontspec}" + "\n"
          r"\setmainfont{texgyretermes-regular.otf}[BoldFont=texgyretermes-bold.otf,ItalicFont=texgyretermes-italic.otf,BoldItalicFont=texgyretermes-bolditalic.otf]" + "\n"
          r"\setsansfont{texgyreheros-regular.otf}[BoldFont=texgyreheros-bold.otf,ItalicFont=texgyreheros-italic.otf,BoldItalicFont=texgyreheros-bolditalic.otf]" + "\n"
          r"\setmonofont{texgyrecursor-regular.otf}[BoldFont=texgyrecursor-bold.otf,ItalicFont=texgyrecursor-italic.otf,BoldItalicFont=texgyrecursor-bolditalic.otf]" + "\n")
out = s.replace(marker, inject, 1)
if (os.path.exists("numbers.tex") and "cisMnFa" not in open("numbers.tex").read()
        and os.path.exists("numbers_tmp_mn.tex")):
    out = out.replace(r"\input{numbers}", r"\input{numbers}" + "\n" + r"\input{numbers_tmp_mn}", 1)
open("preview.tex", "w", encoding="utf8").write(out)
print("preview.tex written")
