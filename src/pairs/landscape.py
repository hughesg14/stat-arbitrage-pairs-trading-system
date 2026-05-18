"""
Pairs should only be drawn from within the same sector. Cross-sector
pairs may show spurious correlation driven by broad market beta rather
than a genuine structural relationship.
 
Universe design principles:
  - Minimum 5 names per sector to generate enough within-sector pairs
  - Liquid, large-cap names only (avoids stale prices and wide spreads)
  - Sectors chosen for structural similarity within group
"""

TECH_LANDSCAPE = [
    "AAPL",   # Apple
    "MSFT",   # Microsoft
    "NVDA",   # Nvidia
    "AMD",    # Advanced Micro Devices
    "GOOGL",  # Alphabet
    "META",   # Meta Platforms
    "INTC",   # Intel
    "QCOM",   # Qualcomm
    "TXN",    # Texas Instruments
    "AVGO",   # Broadcom
]

FINANCIAL_LANDSCAPE = [
    "JPM",    # JPMorgan Chase
    "GS",     # Goldman Sachs
    "MS",     # Morgan Stanley
    "BAC",    # Bank of America
    "C",      # Citigroup
    "WFC",    # Wells Fargo
    "BLK",    # BlackRock
    "SCHW",   # Charles Schwab
    "AXP",    # American Express
    "CB",     # Chubb
]

CONSUMER_LANDSCAPE = [
    "KO",     # Coca-Cola
    "PEP",    # PepsiCo
    "PG",     # Procter & Gamble
    "WMT",    # Walmart
    "COST",   # Costco
    "CL",     # Colgate-Palmolive
    "KMB",    # Kimberly-Clark
    "GIS",    # General Mills
    #"K",      # Kellanova (Kellogg's)
    "MKC",    # McCormick
]

ENERGY_LANDSCAPE = [
    "XOM",    # ExxonMobil
    "CVX",    # Chevron
    "COP",    # ConocoPhillips
    "SLB",    # Schlumberger
    "EOG",    # EOG Resources
    #"PXD",    # Pioneer Natural Resources
    "MPC",    # Marathon Petroleum
    "PSX",    # Phillips 66
    "VLO",    # Valero Energy
    "HAL",    # Halliburton
]

HEALTHCARE_LANDSCAPE = [
    "JNJ",    # Johnson & Johnson
    "UNH",    # UnitedHealth Group
    "PFE",    # Pfizer
    "ABBV",   # AbbVie
    "MRK",    # Merck
    "TMO",    # Thermo Fisher Scientific
    "ABT",    # Abbott Laboratories
    "DHR",    # Danaher
    "BMY",    # Bristol-Myers Squibb
    "AMGN",   # Amgen
]

INDUSTRIAL_LANDSCAPE = [
    "HON",    # Honeywell
    "UPS",    # United Parcel Service
    "CAT",    # Caterpillar
    "DE",     # Deere & Company
    "MMM",    # 3M
    "GE",     # GE Aerospace
    "LMT",    # Lockheed Martin
    "RTX",    # Raytheon Technologies
    "NOC",    # Northrop Grumman
    "BA",     # Boeing
]

FULL_UNIVERSE = (
    TECH_LANDSCAPE
    + FINANCIAL_LANDSCAPE
    + CONSUMER_LANDSCAPE
    + ENERGY_LANDSCAPE
    + HEALTHCARE_LANDSCAPE
    + INDUSTRIAL_LANDSCAPE
)

SECTOR_MAP = {
    "technology":  TECH_LANDSCAPE,
    "financials":  FINANCIAL_LANDSCAPE,
    "consumer":    CONSUMER_LANDSCAPE,
    "energy":      ENERGY_LANDSCAPE,
    "healthcare":  HEALTHCARE_LANDSCAPE,
    "industrials": INDUSTRIAL_LANDSCAPE,
}