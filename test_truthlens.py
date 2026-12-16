"""TruthLens AI - tests. Run: python test_truthlens.py  (needs trained model)"""
import json
from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

import data_utils as du

ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "artifacts" / "truthlens_model.joblib")
samples = json.loads((ROOT / "artifacts" / "samples.json").read_text())
data, _ = du.load_all()
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def p_mis(t):
    return float(model.predict_proba([t])[0][1])


tr = data["train"]
rel = tr[tr.target == 0].iloc[1].text      # a training example (model has seen it)
mis = tr[tr.target == 1].iloc[0].text
print(f"train reliable-like example : {rel[:90]}\ntrain misleading-like example: {mis[:90]}")
check("1. known reliable-like TRAIN example", p_mis(rel) < 0.5, f"P(misleading)={p_mis(rel):.2f}")
check("2. known misleading-like TRAIN example", p_mis(mis) >= 0.5, f"P(misleading)={p_mis(mis):.2f}")
unseen = "The state budget increased school funding by ten percent last year."
check("3. unseen claim returns a valid score", 0 <= p_mis(unseen) <= 1, f"P(misleading)={p_mis(unseen):.2f}")
unrel = "My cat likes sleeping on the sofa and eating tuna."
check("6. unrelated text returns a score (model has no 'unrelated' class)", 0 <= p_mis(unrel) <= 1,
      f"P(misleading)={p_mis(unrel):.2f}  <- shows the model cannot tell non-news from news")
wrong = [s for s in samples if not s["correct"]]
check("7. a claim the model gets WRONG is documented", len(wrong) > 0,
      f"e.g. human label '{wrong[0]['human_label']}' but model says {wrong[0]['model_says']}: {wrong[0]['text'][:70]}")

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
check("A. app launches without exception", not at.exception)
check("B. disclaimer visible", any("Responsible-use" in m.value for m in at.markdown))
at.button[0].click().run()
check("4. empty input -> friendly warning", any("enter" in w.value.lower() for w in at.warning), [w.value for w in at.warning])
at.text_area[0].set_value("Hi there").run(); at.button[0].click().run()
check("5. very short input -> friendly warning", any("too short" in w.value.lower() for w in at.warning))
at.text_area[0].set_value("12345 !!! ???").run(); at.button[0].click().run()
check("5b. invalid (no letters) -> warning", any("readable" in w.value.lower() or "short" in w.value.lower() for w in at.warning))
at.text_area[0].set_value(unseen).run(); at.button[0].click().run()
shown = " ".join(m.value for m in at.markdown)
check("C. prediction + score displayed", ("language pattern" in shown) and ("Model score" in shown) and not at.exception)
check("D. history recorded", len(at.session_state["history"]) == 1)

print(f"\n{sum(results)}/{len(results)} checks passed")
raise SystemExit(0 if all(results) else 1)
