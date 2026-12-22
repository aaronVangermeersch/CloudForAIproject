"""Roep het endpoint aan met één echte product-dag uit data/m5_subset.csv.

python roep_aan.py                              # lokaal, op http://127.0.0.1:8000
python roep_aan.py https://<naam>.onrender.com
"""

import sys
import time

import httpx

PRODUCT_DAG = {
    "item_id": "FOODS_3_064",
    "lag_1": 24.0,
    "lag_7": 36.0,
    "lag_28": 11.0,
    "gem_7": 25.43,
    "gem_28": 25.93,
    "sell_price": 1.0,
    "snap": 0,
    "weekday": "Friday",
    "event_type_1": "geen",
}


def main(argv: list[str]) -> None:
    basis = argv[0] if argv else "http://127.0.0.1:8000"

    antwoord = httpx.post(f"{basis}/predict", json=PRODUCT_DAG, timeout=90)
    print(antwoord.status_code, antwoord.reason_phrase)
    print(antwoord.json())
    if antwoord.status_code != 200:
        return

    with httpx.Client(base_url=basis, timeout=5) as client:
        start = time.perf_counter()
        for _ in range(100):
            client.post("/predict", json=PRODUCT_DAG)
        per_stuk = (time.perf_counter() - start) / 100
    print(f"100 verzoeken, gemiddeld {per_stuk * 1000:.1f} ms per verzoek")


if __name__ == "__main__":
    main(sys.argv[1:])
