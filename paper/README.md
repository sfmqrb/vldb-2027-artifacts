# The Paper

The LaTeX source of the paper as submitted, and its PDF, [`main.pdf`](main.pdf).

```bash
bash run_all.sh --docker redraw --with-paper   # the figures from our measurements, and the paper with them
bash run_all.sh --docker full --with-paper     # the same from new measurements of everything
```

`--with-paper` copies this folder to `my_paper/`, replaces the five figures that [`plots/paper.txt`](../plots/paper.txt) lists with the ones just drawn, and compiles `my_paper/main.pdf`. The other four figures are drawings. It goes only with `redraw` and `full`, and only without an option that leaves measurements out: the paper is compiled from all of its measurements or not at all.

`main.pdf` was compiled with TeX Live 2025, which `--docker` also uses. Another version of TeX Live breaks some lines elsewhere, so that the text can end a few lines later.

The licence of this repository covers its code and its measurements. The paper is under arXiv's [non-exclusive licence to distribute](http://arxiv.org/licenses/nonexclusive-distrib/1.0/). `acmart.cls`, `ACM-Reference-Format.bst` and `pvldb.sty` are the style files of ACM and PVLDB.
