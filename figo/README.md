# Reproducing the numerical figures

In the root directory, run the following commands with CPython 3.11.

~~~sh
python -B -S opening.py --out local-proof
python -B -S depth_plot.py --out local-proof/depth.tex
python -B -S touch_plot.py --out local-proof/touch.tex
~~~

- Figure 1a uses repository 10000442 in sample A. The identifiers for X and Y are 10002871 and 10003845. The [trace](opening.csv) records all eight panels. Only the last panel has at least five candidates and contributes to the score.
- Figure 1b uses [per-repository counts](overlap.csv) recalculated from the [schedule](../supplement/witness.json). The two panels appear in [opening.tex](opening.tex) and [the preview](opening.png).
- Supplement Figure 2 is a conceptual illustration. It contains no experimental data.
- Supplement Figure 3 uses [depth.tex](depth.tex) and the comparisons in [the summary folder](../summary/).
- Main Figure 2 (Supplement Figure 4) uses [touch.tex](touch.tex) and the four scores in [sixth.csv](../transfer/reference/sixth.csv). The plotted coordinates use all recorded digits. Only labels are rounded.

Compare the three TeX and two CSV outputs under `local-proof` with their namesakes here. The PNG is a preview for the offline explorer.

To typeset the vector charts, install XeLaTeX with TikZ, standalone and fontspec, and make Times New Roman available to the system. No font files are distributed here. From the package root, run the following commands. To build the regenerated versions, first copy [figstyle.tex](figstyle.tex) into `local-proof` and use that directory in place of `figo`.

~~~sh
cd figo
xelatex -no-shell-escape -halt-on-error opening.tex
xelatex -no-shell-escape -halt-on-error depth.tex
xelatex -no-shell-escape -halt-on-error touch.tex
~~~

TeX source and data are deterministic. PDF metadata and font subsets can vary by installation.
