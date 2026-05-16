from src.backtest.engine import MeanReversionBacktest
import pandas as pd
import numpy as np

spread = pd.Series(np.random.normal(0, 1, 200))
zscore = (spread - spread.mean()) / spread.std()

engine = MeanReversionBacktest(entry_z=2.0)

pnl1 = engine.run(spread, zscore)[0]

print(pnl1.head())
print(pnl1.sum(), pnl1.abs().mean())

pnl2 = engine.run(spread, zscore)[0]

print((pnl1 == pnl2).all())