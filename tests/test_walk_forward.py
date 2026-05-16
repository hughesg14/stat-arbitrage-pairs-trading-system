from src.evaluation.walk_forward import WalkForward
import pandas as pd
import numpy as np

np.random.seed(42)

y = pd.Series(np.random.normal(0, 1, 500))
x = pd.Series(np.random.normal(0, 1, 500))

wf = WalkForward(window=100, step=20)

result = wf.run(y, x)

print("Betas:", result["betas"], "Length:", len(result["betas"]))

print("Standard Deviation of Betas:", np.std(result["betas"]))