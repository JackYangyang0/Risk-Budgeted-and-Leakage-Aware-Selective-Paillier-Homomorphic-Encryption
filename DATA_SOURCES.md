# Public data and derived fixtures

The two files in `experiments/jss/data/` are the original UCI tabular exports, renamed locally. Both repository records specify the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).

| Local filename | Source and attribution | Official tabular export |
| --- | --- | --- |
| german.csv | Hans Hofmann (1994), *Statlog (German Credit Data)*, UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5NC77) | [UCI data.csv](https://archive.ics.uci.edu/static/public/144/data.csv) |
| default.csv | I-Cheng Yeh (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C55S3H) | [UCI data.csv](https://archive.ics.uci.edu/static/public/350/data.csv) |

The analysis excludes the Default identifier, takes the published target columns as labels, and fits preprocessing on each training partition. The fixture file contains transformed values, held-out positions and expected integer sums derived from the seed-42 split. The scoring models and selection masks are derived research artifacts. The credit records come from the UCI distributions. No institution supplied private records for this study.
