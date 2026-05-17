from itertools import combinations

class PairGenerator:

    def generate_pairs(self, symbols):
        return list(combinations(symbols, 2))