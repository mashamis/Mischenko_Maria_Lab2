from pathlib import Path
import pandas as pd

DTYPES = {
    "district": "category",
    "house_type": "category",
    "elevator": "bool", 
    "renovation": "category", 
    "furniture": "category", 
    "appliances": "bool", 
    "parking": "category", 
    "pets_allowed": "bool", 
    "seller_type": "category",
    "total_area": "float64", 
    "living_area": "float64", 
    "kitchen_area": "float64", 
    "ceiling_height": "float64", 
    "distance_to_center_km": "float64", 
    "response_time_hours": "float64", 
    "rent_rub": "float64"
}
TARGET_COL = "rent_rub"
DATE_COLS = ["publication_date"]
renovation_map = {
    "косметика": "косметический",
    "косм.":  "косметический",
    "евро": "евроремонт",
    "евро-ремонт": "евроремонт",
    "косметический ремонт": "косметический",
    "нет ремонта": "без ремонта",
    "дизайн": "дизайнерский",
    "дизайнерский ремонт": "дизайнерский"
}

def apply_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="mixed", dayfirst=True)
    for col, dtype in DTYPES.items():
        if col in df.columns:
            if dtype == 'category':
                df[col] = df[col].astype(dtype)

                if col == "renovation":
                    df[col] = (df[col].str.strip()
                                    .str.lower()
                                    .replace(renovation_map))
            elif dtype == "float64":
                if col == TARGET_COL:
                    df[col] = df[col].str.replace(' ', '').astype(dtype)
                else:
                    df[col] = df[col].str.replace(',', '.').astype("float64")
            elif dtype == "bool":
                df[col] = df[col].str.lower().map({"да": 1, "нет": 0})
        
    return df