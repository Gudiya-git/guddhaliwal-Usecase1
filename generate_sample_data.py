"""Creates three deliberately messy retail CSVs in data/sample/."""
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

from core.config import SAMPLE_DIR

random.seed(7)
np.random.seed(7)

products = pd.DataFrame({
    "product_id": [f"P{i:03d}" for i in range(1, 13)],
    "product_name": ["Laptop", "Phone", "Headphones", "Monitor", "Tablet", "T-Shirt",
                     "Jeans", "Jacket", "Sneakers", "Coffee Maker", "Blender", "Toaster"],
    "category": ["Electronics"] * 5 + ["Apparel"] * 4 + ["Home"] * 3,
    "unit_cost": [700, 400, 60, 150, 250, 8, 20, 45, 35, 40, 30, 15],
})
products.loc[2, "category"] = "  electronics "      # whitespace / case noise
products.loc[7, "category"] = "APPAREL"
products.loc[10, "category"] = None                 # missing value

stores = pd.DataFrame({
    "store_id": ["S01", "S02", "S03", "S04", "S05"],
    "store_name": ["Downtown", "Mall", "Airport", "Suburb", "Online"],
    "region": ["north", "SOUTH", "East ", "west", "North"],
    "city": ["Chicago", "Houston", "Boston", "Seattle", "Chicago"],
})

rows = []
start = date(2025, 1, 1)
for i in range(1, 401):
    pid = products.sample(1).iloc[0]
    qty = random.randint(1, 5)
    price = round(pid.unit_cost * random.uniform(1.3, 1.8), 2)
    disc = random.choice([0, 0, 5, 10, 15])
    d = start + timedelta(days=random.randint(0, 364))
    fmt = random.choice(["%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"])
    total = round(qty * price * (1 - disc / 100), 2)
    rows.append({
        "transaction_id": f"T{i:05d}", "customer_id": f"C{random.randint(1, 80):03d}",
        "product_id": pid.product_id, "store_id": random.choice(stores.store_id),
        "sale_date": d.strftime(fmt), "quantity": qty, "unit_price": price,
        "discount_pct": disc, "total_amount": total})
sales = pd.DataFrame(rows)
sales["total_amount"] = sales["total_amount"].astype(object)
sales.loc[sales.sample(15).index, "quantity"] = np.nan
sales.loc[sales.sample(10).index, "discount_pct"] = np.nan
sales.loc[sales.sample(8).index, "sale_date"] = None
sales.loc[sales.sample(12).index, "total_amount"] = sales["total_amount"].map(lambda v: f"${v:,.2f}")
sales = pd.concat([sales, sales.sample(20, random_state=1)], ignore_index=True)  # duplicates

SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
sales.to_csv(SAMPLE_DIR / "sales.csv", index=False)
products.to_csv(SAMPLE_DIR / "products.csv", index=False)
stores.to_csv(SAMPLE_DIR / "stores.csv", index=False)
print("Sample data written to", SAMPLE_DIR)
