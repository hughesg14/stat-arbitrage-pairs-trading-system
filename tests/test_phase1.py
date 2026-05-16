from data.loader import MarketDataLoader
from src.features.returns import ReturnsCalculator
from src.models.spread import SpreadModel
from src.backtest.engine import MeanReversionBacktest
from src.backtest.costs import TransactionCostModel
from src.evaluation.metrics import PerformanceMetrics

loader = MarketDataLoader()

msft = loader.load_equity("MSFT", "2020-01-01", "2024-01-01")
aapl = loader.load_equity("AAPL", "2020-01-01", "2024-01-01")

data = msft[["Close"]].join(aapl[["Close"]], how="inner", lsuffix="_msft", rsuffix="_aapl").dropna()

model = SpreadModel()

beta = model.fit_hedge_ratio(
    y=data["Close_msft"],
    x=data["Close_aapl"]
)

print(f"Hedge Ratio (Beta): {beta}")

spread = model.calculate_spread(data["Close_msft"], data["Close_aapl"])

z = model.calculate_zscore(spread)

bt = MeanReversionBacktest(entry_z=2.0, exit_z=0.5)

pnl, positions = bt.run(spread, z)
cost_model = TransactionCostModel(cost_per_trade=0.0005)
pnl_net = cost_model.apply_costs(pnl, positions) 

metrics = PerformanceMetrics()
print("Net PnL Metrics:")
print(metrics.summary(pnl_net))