# Building the notes

Install TeX Live with `latexmk`, Python 3.14, and `uv`. Run these commands from the repository root.

```sh
uv venv --python 3.14
uv pip sync requirements-figures.txt
make PYTHON=.venv/bin/python
```

The default Make target runs `pic/figures.py`, `pic/greeks.py`, and `pic/figures_extra.py` with Matplotlib's headless backend. The three scripts share their colors and fonts through `pic/figstyle.py`, which typesets all labels with LaTeX in the fonts of the notes. Make then runs `latexmk` on `qr.tex` until the contents, citations, cross-references, and index of named results are up to date. The first build takes about a minute and a half. Matplotlib then reuses the typeset labels, and later builds take about ten seconds. Open [qr.pdf](./qr.pdf) to read the notes.

## Running the Python examples

The four examples in Sections 4 and 5 use three additional packages. To run them after the figure setup above, install the tested versions in the same environment.

```sh
uv pip install --python .venv/bin/python pandas==3.1.2 statsmodels==0.15.0 arch==9.0.0
```

The OLS example runs independently. For Section 5, run the four code blocks in order in one Python session. Section 5.3 generates two synthetic log prices with a shared random walk and a stationary spread. The GARCH and cointegration examples reuse those observations.

All four examples ran on Python 3.14.10 with the versions above and the figure dependencies. The numbers quoted in the text match their output. Two warnings are worth interpreting.

- KPSS issued `InterpolationWarning` for both series. The table gives bounds of *p* < 0.01 for the log price and *p* > 0.10 for returns.
- The Johansen test issued `ComplexWarning` when casting to real values. Both eigenvalues in `jo.eig` had zero imaginary part for the supplied seed. Check them again if the data change.
