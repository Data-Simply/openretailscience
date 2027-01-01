"""Regenerate the synthetic transaction datasets used by the example pages in ``docs/examples/``.

The example pages quote numbers computed from these files, so check the affected pages after any change here.

Run from the repo root::

    uv run python docs/scripts/generate_example_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

OUT_DIR = Path(__file__).resolve().parent.parent / "examples" / "data"
YEAR_START = pd.Timestamp("2025-01-01")
DAYS_IN_YEAR = 365
ZSTD_LEVEL = 19

# Coffee: some machine buyers buy their pods elsewhere, and some pod buyers own a machine bought elsewhere.
COFFEE_SEED = 7
COFFEE_CUSTOMERS = 5_000
P_MACHINE = 0.16
P_PODS_WITH_MACHINE = 0.48
P_PODS_WITHOUT_MACHINE = 0.12
MEAN_EXTRA_POD_ORDERS = 11
MEAN_OTHER_ITEMS = 2.5
MACHINE_PRICES = [99.0, 149.0, 199.0, 249.0]
POD_PRICE = 6.5
OTHER_COFFEE_ITEMS = {"Ground Coffee": 7.0, "Tea": 4.0, "Kettles": 35.0, "Mugs": 8.0}

# Jeans: (share of customers, mean extra pairs a year beyond the first, brand mix) per shopper type. The affinity page
# relies on Levi's leading Lee's raw overlap through size alone, while Wrangler shares more of Lee's customers than its
# size predicts.
JEANS_SEED = 42
JEANS_CUSTOMERS = 20_000
JEANS_SEGMENTS = {
    "value": (0.35, 0.55, {"Wrangler": 0.32, "Lee": 0.30, "Levi's": 0.32, "Calvin Klein Jeans": 0.05, "Diesel": 0.01}),
    "mainstream": (
        0.53,
        0.30,
        {"Levi's": 0.55, "Calvin Klein Jeans": 0.30, "Wrangler": 0.08, "Lee": 0.04, "Diesel": 0.03},
    ),
    "premium": (
        0.12,
        0.12,
        {"Diesel": 0.88, "Levi's": 0.07, "Calvin Klein Jeans": 0.04, "Wrangler": 0.005, "Lee": 0.005},
    ),
}
JEANS_PRICES = {"Levi's": 79.0, "Wrangler": 49.0, "Lee": 45.0, "Calvin Klein Jeans": 89.0, "Diesel": 149.0}

# Vitamins: an online shop's first year. Each customer has their own chance of not returning after an order, drawn from
# a beta distribution, and their own reorder cycle. Losses fall with each order only because the customers most likely
# to leave do so first.
VITAMIN_SEED = 11
VITAMIN_CUSTOMERS = 4_000
VITAMIN_STOP_BETA = (0.9, 1.1)
VITAMIN_MEDIAN_CYCLE_DAYS = 32
VITAMIN_CYCLE_SIGMA = 0.35
VITAMIN_GAP_SHAPE = 6
VITAMIN_MAX_ORDERS = 60

# Ice cream: two summers, with £1 off Fernhill throughout the second. Shoppers come and go between summers and most
# favour one brand. The promotion moves some deal seekers' Marlowe trips to Fernhill, brings in some shoppers who would
# not have bought, and adds tubs to Fernhill baskets.
ICE_CREAM_SEED = 11
ICE_CREAM_SHOPPERS = 5_000
SUMMER_STARTS = pd.to_datetime(["2024-06-01", "2025-06-01"])
DAYS_IN_SUMMER = 92
P_BUYS_IN_SUMMER = 0.7
MEAN_EXTRA_TRIPS = 2.0
BRAND_LOYALTY = 0.35  # Beta shape for the chance a trip is Fernhill; lower means shoppers stick to one brand
MEAN_EXTRA_TUBS = 0.4
P_DEAL_SEEKER = 0.4
P_DEAL_SEEKER_SWITCHES = 0.6
P_DRAWN_IN = 0.15
MEAN_PROMOTION_EXTRA_TUBS = 0.25
FERNHILL_PRICES = np.array([5.5, 4.5])
MARLOWE_PRICE = 5.25

# Pet store: customers differ widely in how often they visit and less in how many items they buy per visit. The gammas
# are the spread between customers: the lower the shape, the wider the spread.
PET_STORE_SEED = 11
PET_STORE_CUSTOMERS = 2_000
PET_STORE_VISIT_SHAPE = 1.2
PET_STORE_MEAN_EXTRA_VISITS = 6.0
PET_STORE_EXTRA_ITEMS_SHAPE = 2.0
PET_STORE_MEAN_EXTRA_ITEMS = 0.9
PET_STORE_CATEGORY_MIX = {"Food": 0.45, "Treats": 0.25, "Toys": 0.12, "Health Care": 0.10, "Accessories": 0.08}
PET_STORE_PRICES = {
    "Food": [6.5, 14.0, 28.0, 42.0],
    "Treats": [2.5, 3.5, 5.0],
    "Toys": [4.0, 7.0, 12.0],
    "Health Care": [9.0, 18.0, 30.0],
    "Accessories": [8.0, 15.0, 25.0],
}

# Groceries: a basket is everyday items plus whichever meals or occasions the trip covers. Items added for the same meal
# share baskets more than their sales predict, the everyday items reach every kind of basket, and the slow sellers sell
# so few units that their overlaps are chance.
GROCERY_SEED = 6
GROCERY_BASKETS = 12_000
# Share of all baskets, whatever the trip is for.
GROCERY_EVERYDAY = {
    "Semi-Skimmed Milk": 0.44,
    "Bananas": 0.35,
    "White Bread": 0.22,
    "Free Range Eggs": 0.20,
    "Mature Cheddar": 0.13,
    "Salted Butter": 0.12,
    "Cherry Tomatoes": 0.12,
    "Apples": 0.16,
    "Baked Beans": 0.10,
    "Cucumber": 0.11,
    "Chicken Breast Fillets": 0.07,
    "Tortilla Wraps": 0.012,
    "Fajita Seasoning": 0.009,
    "Salsa": 0.015,
    "Guacamole": 0.018,
    "Soured Cream": 0.018,
    "Mixed Peppers": 0.05,
}
# (share of baskets, chance of each item when shopping for it)
GROCERY_OCCASIONS = {
    "fajitas": (
        0.045,
        {
            "Tortilla Wraps": 0.70,
            "Fajita Seasoning": 0.45,
            "Mixed Peppers": 0.50,
            "Chicken Breast Fillets": 0.45,
            "Salsa": 0.34,
            "Guacamole": 0.27,
            "Soured Cream": 0.28,
            "Mature Cheddar": 0.20,
        },
    ),
    "packed lunches": (
        0.14,
        {
            "White Bread": 0.45,
            "Tortilla Wraps": 0.17,
            "Sliced Ham": 0.40,
            "Mature Cheddar": 0.25,
            "Cucumber": 0.25,
            "Crisps Multipack": 0.40,
            "Fruit Yoghurts": 0.35,
        },
    ),
    "bolognese": (
        0.09,
        {
            "Spaghetti": 0.60,
            "Beef Mince": 0.60,
            "Chopped Tomatoes": 0.55,
            "Brown Onions": 0.40,
            "Garlic": 0.30,
            "Parmesan": 0.25,
        },
    ),
    "curry": (
        0.06,
        {
            "Curry Sauce": 0.55,
            "Basmati Rice": 0.45,
            "Naan Bread": 0.50,
            "Chicken Breast Fillets": 0.45,
            "Brown Onions": 0.30,
        },
    ),
    "roast": (
        0.07,
        {"Whole Chicken": 0.55, "Potatoes": 0.60, "Carrots": 0.55, "Broccoli": 0.40, "Gravy Granules": 0.30},
    ),
    "breakfast": (0.13, {"Porridge Oats": 0.35, "Corn Flakes": 0.35, "Orange Juice": 0.40, "Fruit Yoghurts": 0.25}),
    "night in": (0.10, {"Lager 4 Pack": 0.40, "Tortilla Chips": 0.35, "Salsa": 0.12, "Frozen Pizza": 0.40}),
    "cleaning": (0.09, {"Washing Up Liquid": 0.45, "Toilet Roll": 0.55, "Laundry Capsules": 0.35}),
}
GROCERY_SLOW_SELLERS = [
    "Anchovy Fillets", "Artichoke Hearts", "Black Treacle", "Capers", "Celeriac", "Cornichons", "Dried Apricots",
    "Dukkah", "Fig Jam", "Ground Almonds", "Harissa Paste", "Juniper Berries", "Lemongrass", "Liquorice",
    "Marzipan", "Miso Paste", "Orange Blossom Water", "Pickled Beetroot", "Pickled Walnuts", "Pine Nuts", "Polenta",
    "Pomegranate Molasses", "Quail Eggs", "Rice Paper", "Rye Crackers", "Saffron", "Sherry Vinegar", "Star Anise",
    "Tahini", "Truffle Oil", "Umeboshi Plums", "Vine Leaves", "Wasabi Paste", "Wild Rice",
]  # fmt: skip
SLOW_SELLER_RATE = 0.0003

# Pet food: July to September of two years. Every shelf price rose in the second year and customers visit less often,
# while recruitment replaces the customers who leave and baskets keep the same size.
PET_FOOD_SEED = 11
PET_FOOD_CUSTOMERS = 2_000  # in each year
PET_FOOD_JOINERS = 300  # customers of 2024 who leave, and the new customers of 2025 who replace them
PET_FOOD_MEAN_VISITS = {2024: 4.5, 2025: 4.15}
PET_FOOD_VISIT_SHAPE = 3.0  # gamma shape of the visit rate across customers
PET_FOOD_MEAN_EXTRA_LINES = 0.8
PET_FOOD_MEAN_EXTRA_UNITS = 0.4
PET_FOOD_QUARTER_START = "07-01"
PET_FOOD_QUARTER_DAYS = 92
PET_FOOD_PRODUCTS = {  # share of lines, 2024 price, 2025 price
    "Dry Dog Food": (0.20, 18.00, 19.75),
    "Wet Dog Food": (0.16, 6.50, 7.25),
    "Dry Cat Food": (0.14, 11.00, 12.00),
    "Wet Cat Food": (0.18, 5.50, 6.00),
    "Cat Litter": (0.12, 8.00, 8.75),
    "Dog Treats": (0.12, 3.50, 3.75),
    "Cat Treats": (0.08, 2.50, 2.75),
}


def _coffee(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for customer_id in range(1, COFFEE_CUSTOMERS + 1):
        machine = rng.random() < P_MACHINE
        pods = rng.random() < (P_PODS_WITH_MACHINE if machine else P_PODS_WITHOUT_MACHINE)
        if machine:
            rows.append((customer_id, "Coffee Machines", float(rng.choice(MACHINE_PRICES))))
        if pods:
            rows += [(customer_id, "Coffee Pods", POD_PRICE)] * (1 + rng.poisson(MEAN_EXTRA_POD_ORDERS))
        n_other = rng.poisson(MEAN_OTHER_ITEMS) + (0 if machine or pods else 1)
        rows += [
            (customer_id, str(item), OTHER_COFFEE_ITEMS[item]) for item in rng.choice(list(OTHER_COFFEE_ITEMS), n_other)
        ]
    return _one_item_visits(pd.DataFrame(rows, columns=["customer_id", "category_name", "unit_spend"]), rng)


def _jeans(rng: np.random.Generator) -> pd.DataFrame:
    names = list(JEANS_SEGMENTS)
    segment = rng.choice(names, size=JEANS_CUSTOMERS, p=[JEANS_SEGMENTS[s][0] for s in names])
    n_pairs = 1 + rng.poisson([JEANS_SEGMENTS[s][1] for s in segment])
    customer_segment = np.repeat(segment, n_pairs)
    brands = np.empty(len(customer_segment), dtype=object)
    for name in names:
        mask = customer_segment == name
        mix = JEANS_SEGMENTS[name][2]
        brands[mask] = rng.choice(list(mix), size=mask.sum(), p=list(mix.values()))
    items = pd.DataFrame(
        {
            "customer_id": np.repeat(np.arange(1, JEANS_CUSTOMERS + 1), n_pairs),
            "brand_name": brands,
            "unit_spend": pd.Series(brands).map(JEANS_PRICES).to_numpy(),
        },
    )
    return _one_item_visits(items, rng)


def _vitamins(rng: np.random.Generator) -> pd.DataFrame:
    p_stop = rng.beta(*VITAMIN_STOP_BETA, VITAMIN_CUSTOMERS)
    cycle = VITAMIN_MEDIAN_CYCLE_DAYS * rng.lognormal(0, VITAMIN_CYCLE_SIGMA, VITAMIN_CUSTOMERS)
    n_orders = rng.geometric(p_stop)
    gaps = rng.gamma(VITAMIN_GAP_SHAPE, (cycle / VITAMIN_GAP_SHAPE)[:, None], (VITAMIN_CUSTOMERS, VITAMIN_MAX_ORDERS))
    gaps = np.ceil(gaps).astype(int)
    gaps[:, 0] = rng.integers(0, DAYS_IN_YEAR, VITAMIN_CUSTOMERS)
    order_day = gaps.cumsum(axis=1)
    customer, order = np.nonzero((np.arange(VITAMIN_MAX_ORDERS) < n_orders[:, None]) & (order_day < DAYS_IN_YEAR))
    return pd.DataFrame(
        {
            "customer_id": (customer + 1).astype("int32"),
            "transaction_date": YEAR_START + pd.to_timedelta(order_day[customer, order], unit="D"),
        },
    )


def _ice_cream(rng: np.random.Generator) -> pd.DataFrame:
    n = ICE_CREAM_SHOPPERS
    p_fernhill = rng.beta(BRAND_LOYALTY, BRAND_LOYALTY, n)
    deal_seeker = rng.random(n) < P_DEAL_SEEKER
    buys = rng.random((n, 2)) < P_BUYS_IN_SUMMER
    drawn_in = ~buys[:, 1] & (rng.random(n) < P_DRAWN_IN)
    trips = np.where(buys, 1 + rng.poisson(rng.gamma(1, MEAN_EXTRA_TRIPS, (n, 1)), (n, 2)), 0)
    trips[:, 1] += drawn_in

    shopper = np.repeat(np.tile(np.arange(n), 2), trips.T.ravel())
    summer = np.repeat([0, 1], trips.sum(axis=0))
    promotion = summer == 1
    switches = deal_seeker[shopper] & (rng.random(len(shopper)) < P_DEAL_SEEKER_SWITCHES)
    fernhill = rng.random(len(shopper)) < p_fernhill[shopper]
    fernhill |= promotion & (drawn_in[shopper] | switches)
    tubs = 1 + rng.poisson(MEAN_EXTRA_TUBS + MEAN_PROMOTION_EXTRA_TUBS * (promotion & fernhill))
    trips_made = pd.DataFrame(
        {
            "transaction_date": SUMMER_STARTS[summer]
            + pd.to_timedelta(rng.integers(0, DAYS_IN_SUMMER, len(shopper)), unit="D"),
            "customer_id": shopper + 1,
            "brand_name": np.where(fernhill, "Fernhill", "Marlowe"),
            "unit_quantity": tubs,
            "unit_spend": tubs * np.where(fernhill, FERNHILL_PRICES[summer], MARLOWE_PRICE),
        },
    )
    return _number_transactions(trips_made)


def _pet_store(rng: np.random.Generator) -> pd.DataFrame:
    n_visits = 1 + rng.poisson(
        rng.gamma(PET_STORE_VISIT_SHAPE, PET_STORE_MEAN_EXTRA_VISITS / PET_STORE_VISIT_SHAPE, PET_STORE_CUSTOMERS)
    )
    extra_items = rng.gamma(
        PET_STORE_EXTRA_ITEMS_SHAPE, PET_STORE_MEAN_EXTRA_ITEMS / PET_STORE_EXTRA_ITEMS_SHAPE, PET_STORE_CUSTOMERS
    )
    visits = pd.DataFrame(
        {
            "transaction_date": YEAR_START + pd.to_timedelta(rng.integers(0, DAYS_IN_YEAR, n_visits.sum()), unit="D"),
            "customer_id": np.repeat(np.arange(1, PET_STORE_CUSTOMERS + 1), n_visits),
            "n_items": 1 + rng.poisson(np.repeat(extra_items, n_visits)),
        },
    ).sort_values(["customer_id", "transaction_date"], ignore_index=True)
    visits.insert(0, "transaction_id", np.arange(1, len(visits) + 1))
    items = visits.loc[visits.index.repeat(visits.pop("n_items"))].reset_index(drop=True)
    categories = rng.choice(list(PET_STORE_CATEGORY_MIX), len(items), p=list(PET_STORE_CATEGORY_MIX.values()))
    prices = np.empty(len(items))
    for category, price_points in PET_STORE_PRICES.items():
        mask = categories == category
        prices[mask] = rng.choice(price_points, mask.sum())
    return items.assign(category_name=categories, unit_spend=prices)


def _grocery(rng: np.random.Generator) -> pd.DataFrame:
    chances = pd.DataFrame(
        [
            GROCERY_EVERYDAY,
            dict.fromkeys(GROCERY_SLOW_SELLERS, SLOW_SELLER_RATE),
            *(items for _, items in GROCERY_OCCASIONS.values()),
        ],
    ).fillna(0.0)
    # The first two rows apply to every basket, the rest only to baskets bought for that occasion.
    reach = [1.0, 1.0, *(share for share, _ in GROCERY_OCCASIONS.values())]
    in_basket = np.zeros((GROCERY_BASKETS, chances.shape[1]), dtype=bool)
    for share, item_chances in zip(reach, chances.to_numpy(), strict=True):
        shopping_for_it = rng.random((GROCERY_BASKETS, 1)) < share
        in_basket |= shopping_for_it & (rng.random(in_basket.shape) < item_chances)
    basket, item = np.nonzero(in_basket)
    days = np.sort(rng.integers(0, DAYS_IN_YEAR, GROCERY_BASKETS))
    return pd.DataFrame(
        {
            "transaction_id": basket + 1,
            "transaction_date": YEAR_START + pd.to_timedelta(days[basket], unit="D"),
            "product_name": chances.columns[item],
        },
    )


def _pet_food(rng: np.random.Generator) -> pd.DataFrame:
    names = np.array(list(PET_FOOD_PRODUCTS))
    shares, *prices = zip(*PET_FOOD_PRODUCTS.values(), strict=True)
    appetite = rng.gamma(PET_FOOD_VISIT_SHAPE, 1 / PET_FOOD_VISIT_SHAPE, PET_FOOD_CUSTOMERS + PET_FOOD_JOINERS)
    years = []
    for i, (year, mean_visits) in enumerate(PET_FOOD_MEAN_VISITS.items()):
        customers = np.arange(PET_FOOD_CUSTOMERS) + i * PET_FOOD_JOINERS
        visit_customer = np.repeat(customers, rng.poisson(appetite[customers] * mean_visits))
        n_lines = 1 + rng.poisson(PET_FOOD_MEAN_EXTRA_LINES, len(visit_customer))
        visit_date = pd.Timestamp(f"{year}-{PET_FOOD_QUARTER_START}") + pd.to_timedelta(
            rng.integers(0, PET_FOOD_QUARTER_DAYS, len(visit_customer)),
            unit="D",
        )
        product = rng.choice(len(names), n_lines.sum(), p=shares)
        quantity = 1 + rng.poisson(PET_FOOD_MEAN_EXTRA_UNITS, len(product))
        years.append(
            pd.DataFrame(
                {
                    "visit": np.repeat(np.arange(len(visit_customer)), n_lines),
                    "transaction_date": np.repeat(visit_date, n_lines),
                    "customer_id": np.repeat(visit_customer, n_lines) + 1,
                    "product_id": product + 1,
                    "product_name": names[product],
                    "unit_quantity": quantity,
                    "unit_spend": np.array(prices[i])[product] * quantity,
                },
            ),
        )
    df = pd.concat(years, ignore_index=True)
    visit_keys = ["transaction_date", "customer_id", "visit"]
    # A product picked twice in one visit is one row with a higher quantity.
    product_keys = ["product_id", "product_name"]
    df = df.groupby([*visit_keys, *product_keys], as_index=False)[["unit_quantity", "unit_spend"]].sum()
    df = df.assign(year=df["transaction_date"].dt.year).sort_values(["year", "customer_id", *visit_keys], kind="stable")
    df.insert(0, "transaction_id", df.groupby(["year", "customer_id", *visit_keys], sort=False).ngroup() + 1)
    return df.drop(columns=["year", "visit"]).reset_index(drop=True)


def _one_item_visits(items: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    dates = YEAR_START + pd.to_timedelta(rng.integers(0, DAYS_IN_YEAR, len(items)), unit="D")
    items.insert(0, "transaction_date", dates)
    return _number_transactions(items)


def _number_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["customer_id", "transaction_date"], kind="stable", ignore_index=True)
    df.insert(0, "transaction_id", np.arange(1, len(df) + 1))
    return df


def _write(df: pd.DataFrame, name: str) -> None:
    ints = ("transaction_id", "customer_id", "product_id", "unit_quantity")
    dtypes = {**dict.fromkeys(ints, "int32"), "unit_spend": "float32"}
    # Delta encoding shrinks the sorted ID columns to almost nothing; the default dictionary encoding doesn't, and
    # makes up most of the file.
    ids = [col for col in ("transaction_id", "customer_id") if col in df.columns]
    pq.write_table(
        pa.Table.from_pandas(df.astype({k: v for k, v in dtypes.items() if k in df.columns}), preserve_index=False),
        OUT_DIR / f"{name}_transactions.parquet",
        compression="zstd",
        compression_level=ZSTD_LEVEL,
        use_dictionary=[col for col in df.columns if col not in ids],
        column_encoding=dict.fromkeys(ids, "DELTA_BINARY_PACKED"),
    )


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    _write(_coffee(np.random.default_rng(COFFEE_SEED)), "coffee")
    _write(_jeans(np.random.default_rng(JEANS_SEED)), "jeans")
    _write(_vitamins(np.random.default_rng(VITAMIN_SEED)), "vitamins")
    _write(_ice_cream(np.random.default_rng(ICE_CREAM_SEED)), "ice_cream")
    _write(_pet_store(np.random.default_rng(PET_STORE_SEED)), "pet_store")
    _write(_grocery(np.random.default_rng(GROCERY_SEED)), "grocery")
    _write(_pet_food(np.random.default_rng(PET_FOOD_SEED)), "pet_food")
