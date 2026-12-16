"""Builds the single-file browser version: python build_web.py  ->  web/index.html"""
from pathlib import Path
R = Path(__file__).resolve().parent
rd = lambda p: (R / p).read_text().replace("</", "<\\/")
html = (R / "web/template.html").read_text()
for key, path in (("__MODEL__", "web/model.json"), ("__METRICS__", "artifacts/metrics.json"), ("__SAMPLES__", "artifacts/samples.json")):
    html = html.replace(key, rd(path))
for output in ("web/index.html", "docs/index.html"):
    (R / output).write_text(html)
    print(f"{output} bytes:", len(html.encode()))
