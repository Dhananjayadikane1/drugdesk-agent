"""Load the UCI Drug Review dataset (Drugs.com) into SQLite.

Download first: https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com
Unzip so you have drugsComTrain_raw.tsv and drugsComTest_raw.tsv.

Usage: python load_reviews.py path/to/unzipped_folder   -> reviews.db
"""
import html
import sqlite3
import sys
from pathlib import Path

import pandas as pd

folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
df = pd.concat(pd.read_csv(folder / f, sep="\t") for f in ["drugsComTrain_raw.tsv", "drugsComTest_raw.tsv"])
df = pd.DataFrame({
    "drug": df["drugName"].str.lower().str.strip(),
    "condition": df["condition"],
    "review": df["review"].map(lambda t: html.unescape(str(t)).strip('"')),
    "rating": df["rating"],
    "useful": df["usefulCount"],
})

with sqlite3.connect("reviews.db") as con:
    df.to_sql("reviews", con, if_exists="replace", index=False)
    con.execute("CREATE INDEX IF NOT EXISTS idx_drug ON reviews(drug)")
print(f"loaded {len(df):,} reviews for {df.drug.nunique():,} drugs into reviews.db")
