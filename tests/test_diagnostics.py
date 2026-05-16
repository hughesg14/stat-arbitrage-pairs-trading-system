import numpy as np
import pandas as pd
from src.models.diagnostics import SpreadDiagnostics

diag = SpreadDiagnostics()

series = pd.Series(np.random.normal(0, 1, 200))

adf_result = diag.adf_test(series)

print(adf_result)

noise = pd.Series(np.random.normal(0, 1, 300))
rw = pd.Series(np.cumsum(np.random.normal(0, 1, 300)))

print(diag.adf_test(noise)["stationary"], diag.adf_test(rw)["stationary"])

print(diag.half_life(series))

trend = pd.Series(np.linspace(0, 10, 200) + np.random.normal(0, 0.5, 200))
print(diag.half_life(trend))
