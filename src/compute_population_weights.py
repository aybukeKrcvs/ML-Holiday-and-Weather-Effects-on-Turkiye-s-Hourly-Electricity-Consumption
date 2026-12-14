"""Compute population weights for the seven weather cities.

Each city represents one geographic region. A city's weight is its region's share
of Türkiye's population, averaged over the TRAINING years only (2018-2023), so
no information from the 2024 validation or 2025 test year is used.

Input  : data/population_by_province.csv  (81 rows, TÜİK ADNKS)
         columns: il,2018,2019,2020,2021,2022,2023
Output : data/population_weights.csv and a CITY_WEIGHTS dict to paste into src/config.py

Usage (from the repository root):
    python src/compute_population_weights.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "population_by_province.csv"
OUTPUT = ROOT / "data" / "population_weights.csv"
YEARS = ["2018", "2019", "2020", "2021", "2022", "2023"]  # training years only

# Seven geographic regions (81 provinces, standard assignment by province centre)
REGIONS = {
    "Marmara": ["Balıkesir", "Bilecik", "Bursa", "Çanakkale", "Edirne", "İstanbul",
                "Kırklareli", "Kocaeli", "Sakarya", "Tekirdağ", "Yalova"],
    "Ege": ["Afyonkarahisar", "Aydın", "Denizli", "İzmir", "Kütahya", "Manisa",
            "Muğla", "Uşak"],
    "Akdeniz": ["Adana", "Antalya", "Burdur", "Hatay", "Isparta", "Kahramanmaraş",
                "Mersin", "Osmaniye"],
    "İç Anadolu": ["Aksaray", "Ankara", "Çankırı", "Eskişehir", "Karaman", "Kayseri",
                   "Kırıkkale", "Kırşehir", "Konya", "Nevşehir", "Niğde", "Sivas", "Yozgat"],
    "Karadeniz": ["Amasya", "Artvin", "Bartın", "Bayburt", "Bolu", "Çorum", "Düzce",
                  "Giresun", "Gümüşhane", "Karabük", "Kastamonu", "Ordu", "Rize",
                  "Samsun", "Sinop", "Tokat", "Trabzon", "Zonguldak"],
    "Doğu Anadolu": ["Ağrı", "Ardahan", "Bingöl", "Bitlis", "Elazığ", "Erzincan",
                     "Erzurum", "Hakkari", "Iğdır", "Kars", "Malatya", "Muş",
                     "Tunceli", "Van"],
    "Güneydoğu Anadolu": ["Adıyaman", "Batman", "Diyarbakır", "Gaziantep", "Kilis",
                          "Mardin", "Siirt", "Şanlıurfa", "Şırnak"],
}

# Which region each weather city represents (keys must match CITIES in config.py)
CITY_REGION = {
    "istanbul": "Marmara",
    "izmir": "Ege",
    "antalya": "Akdeniz",
    "ankara": "İç Anadolu",
    "samsun": "Karadeniz",
    "erzurum": "Doğu Anadolu",
    "gaziantep": "Güneydoğu Anadolu",
}


def normalise(name: str) -> str:
    """Make Turkish province names comparable: 'İSTANBUL', 'Istanbul', 'istanbul' -> 'istanbul'."""
    s = str(name).strip().replace("İ", "i").replace("I", "ı").lower()
    return s.translate(str.maketrans("çğıöşü", "cgiosu"))


def main() -> None:
    assert sum(len(v) for v in REGIONS.values()) == 81, "Region table must list 81 provinces"
    province_to_region = {normalise(p): r for r, ps in REGIONS.items() for p in ps}

    # sep=None auto-detects ";" (Turkish Excel) or ","; utf-8-sig drops the Excel BOM
    df = pd.read_csv(INPUT, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    missing_years = [y for y in YEARS if y not in df.columns]
    if missing_years:
        raise SystemExit(f"Input lacks year columns: {missing_years}")
    for y in YEARS:  # TÜİK numbers may arrive as '15.840.900'
        df[y] = pd.to_numeric(df[y].astype(str).str.replace(".", "", regex=False)
                              .str.replace(",", "", regex=False))

    df["region"] = df["il"].map(lambda n: province_to_region.get(normalise(n)))
    unmatched = df.loc[df["region"].isna(), "il"].tolist()
    if unmatched or len(df) != 81:
        raise SystemExit(f"Expected 81 matched provinces; got {len(df)} rows, unmatched: {unmatched}")

    region_pop = df.groupby("region")[YEARS].sum()
    shares = region_pop / region_pop.sum()                 # share of Türkiye, per year
    mean_share = shares.mean(axis=1)                       # average over 2018-2023
    change_pp = (shares.max(axis=1) - shares.min(axis=1)) * 100

    out = pd.DataFrame({
        "region": mean_share.index,
        "weight_2018_2023_mean": mean_share.values,
        "max_minus_min_share_pp": change_pp.values,
    })
    out["city"] = out["region"].map({r: c for c, r in CITY_REGION.items()})
    out = out[["city", "region", "weight_2018_2023_mean", "max_minus_min_share_pp"]]
    out.to_csv(OUTPUT, index=False)

    print(out.round(4).to_string(index=False))
    print(f"\nWeights sum to {mean_share.sum():.6f}")
    print(f"Largest change in any region's share over 2018-2023: {change_pp.max():.2f} percentage points")
    print("\nPaste into src/config.py:\nCITY_WEIGHTS = {")
    for city, region in CITY_REGION.items():
        print(f'    "{city}": {mean_share[region]:.4f},  # {region}')
    print("}")


if __name__ == "__main__":
    main()
