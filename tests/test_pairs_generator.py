from src.pairs.generator import PairGenerator
from src.pairs.landscape import TECH_LANDSCAPE

gen = PairGenerator()

pairs = gen.generate_pairs(TECH_LANDSCAPE)

print(pairs)