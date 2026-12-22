# Reproducing the numerical figures

In the root directory, run the following commands with CPython 3.11.

~~~sh
python -B -S opening.py --out local-proof
python -B -S depth_plot.py --out local-proof/depth.tex
~~~

- Figure 1a uses repository 10000442 in sample A. The identifiers for X and Y are 10002871 and 10003845. The [trace](opening.csv) records all eight panels. Only the last panel has at least five candidates and contributes to the score.
- Figure 1b uses [per-repository counts](overlap.csv) recalculated from the [schedule](../supplement/witness.json). The two panels appear in [opening.tex](opening.tex) and [the preview](opening.png).
- Figure 2 in the article is a conceptual illustration. It contains no experimental data.
- Figure 3 uses [depth.tex](depth.tex) and the comparisons in [the summary folder](../summary/).

The four generated files under local-proof have the same names as their references in this folder. Compare the CSV and TeX bytes to test figure regeneration. The PNG is a rendering for inspection.
