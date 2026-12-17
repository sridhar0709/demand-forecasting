from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import Ridge


def forecast(seed=711):
    rng = np.random.default_rng(seed)
    t = np.arange(420)
    y = rng.poisson(90 + 0.19 * t + 25 * np.sin(2 * np.pi * t / 7))
    x = np.column_stack([t, np.sin(2 * np.pi * t / 7), np.cos(2 * np.pi * t / 7)])
    folds = []
    for start in range(280, 420, 28):
        model = Ridge().fit(x[:start], y[:start])
        actual = y[start:start + 28]
        pred = np.maximum(0, model.predict(x[start:start + 28]))
        baseline = np.tile(y[start - 7:start], 4)
        folds.append([float(np.abs(actual - z).mean()) for z in (pred, baseline)])
    model, naive = np.mean(folds, axis=0)
    wins = sum((a < b for a, b in folds))
    return dict(folds=folds, model_mae=model, baseline_mae=naive, wins=wins, decision='Pilot' if wins >= 4 and model < 0.9 * naive else 'Keep baseline')


if __name__ == "__main__":
    result = forecast()
    print(result["decision"])
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=2) + "\n")
