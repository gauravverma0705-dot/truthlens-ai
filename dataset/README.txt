TruthLens AI - Dataset folder
=============================

This folder must contain the official LIAR dataset split files:

    train.tsv   (training split)
    valid.tsv   (validation split)
    test.tsv    (held-out test split)

Source / provenance
-------------------
The LIAR dataset is by Wang (2017): https://aclanthology.org/P17-2067/
The original download host (www.cs.ucsb.edu/~william/data/liar_dataset.zip) was
not reachable from the development sandbox, so these three files were
downloaded UNMODIFIED from a public GitHub mirror:
    https://github.com/tfs4/liar_dataset  (branch: master)
This mirror is third-party. The files match the official split sizes
(train 10,269 / valid 1,284 / test 1,283 rows, 14 tab-separated columns, no
header), but they have not been byte-compared with the official zip.
To double-check, download the official zip yourself and compare SHA-256:
    train.tsv  23ef8cb7ff57b25c941100d0744039cebc595d65a67ea190f72b330a658d8c36
    valid.tsv  8dd3d7ed1a11e78ed7df090c9eddb0f91147f895850c78d49dd7b4e88fd09a16
    test.tsv   ee41e2c741e0019216952625145af8c4aa8c8d3057ec68284b134267bb845e6f
(Windows: certutil -hashfile train.tsv SHA256)

The official splits must be used; test data must never be used for model
fitting.

Label grouping used in this project (an experimental labeling decision,
not an objective definition of credibility):
    Reliable-like   : true, mostly-true
    Misleading-like : barely-true, false, pants-fire
    Excluded        : half-true

Note: LIAR contains short fact-checked claims, not full news articles.
