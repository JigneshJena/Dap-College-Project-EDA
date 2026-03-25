"""
Generate realistic Surat Street Food dataset
with user-specified food items + real Surat locations.
"""
import pandas as pd
import numpy as np

np.random.seed(42)

# ── Food Items (user-specified) ──────────────────────────────────
# Format: (item_name, category, base_weight, price_min, price_max)
# Higher weight = more popular = appears more in data

food_catalog = [
    # ── ICONIC SURAT ITEMS (very high weight = top ranks) ────────
    ("Aloo Puri",           "Surat Special",   90,  20,  60),
    ("Khawsa",              "Surat Special",   75,  30,  70),
    ("Rasawala Khaman",     "Surat Special",   72,  20,  50),
    ("Sev Khamani",         "Surat Special",   70,  20,  50),
    ("Locho",               "Surat Special",   68,  25,  60),
    ("Cheese Locho",        "Surat Special",   65,  40,  80),
    ("Fafda Jalebi",        "Surat Special",   63,  30,  70),
    ("Dalwala Samosa",      "Surat Special",   60,  15,  40),
    ("Idli Vada",           "South Indian",    62,  30,  70),
    ("Dhokla",              "Gujarati",        58,  20,  50),

    # ── STREET SNACKS (medium-high weight) ──────────────────────
    ("Pani Puri",           "Chaat",           55,  30,  60),
    ("Bhel Puri",           "Chaat",           52,  25,  50),
    ("Poha",                "Breakfast",       50,  20,  50),
    ("Vada Pav",            "Street Snack",    50,  20,  50),
    ("Dabeli",              "Street Snack",    48,  20,  50),
    ("Ragda Pattice",       "Chaat",           45,  30,  70),
    ("Collegian Bhel",      "Chaat",           43,  30,  70),
    ("Bhajiya",             "Snack",           42,  20,  60),
    ("Ponk Vada",           "Surat Special",   40,  30,  70),
    ("Patra",               "Gujarati",        38,  25,  60),
    ("Khichyu",             "Gujarati",        35,  20,  50),
    ("Bhungda Batata",      "Surat Special",   33,  20,  50),
    ("Nankhatai",           "Sweets",          30,  15,  40),

    # ── DRINKS & DESSERTS (medium weight) ───────────────────────
    ("Masala Chai",         "Drinks",          48,  10,  30),
    ("Lassi",               "Drinks",          45,  30,  80),
    ("Thickshake",          "Drinks",          40,  60, 150),
    ("Cold Coco",           "Drinks",          38,  30,  80),
    ("Ghari",               "Sweets",          35,  40, 120),
    ("Undhiyu",             "Gujarati",        32,  80, 200),
    ("Jalebi",              "Sweets",          38,  20,  50),
    ("Khaja",               "Sweets",          28,  20,  60),

    # ── FAST FOOD & FUSION (medium weight) ──────────────────────
    ("Frankie",             "Fast Food",       42,  50, 120),
    ("Maggie",              "Fast Food",       38,  40, 100),
    ("Pizza Sandwich",      "Fast Food",       35,  60, 150),
    ("Burger",              "Fast Food",       33,  60, 150),
    ("Bread Pakoda",        "Fast Food",       30,  20,  60),
    ("Chinese Puff Pav",    "Fast Food",       28,  40, 100),
    ("Shawarma",            "Fast Food",       30,  80, 180),
    ("Momo",                "Fast Food",       35,  50, 120),
    ("Dosa",                "South Indian",    38,  50, 120),

    # ── CHINESE / FUSION (lower weight) ─────────────────────────
    ("Chinese Rolls",       "Chinese",         32,  50, 120),
    ("Manchurian",          "Chinese",         30,  60, 140),
    ("Fried Rice",          "Chinese",         28,  60, 150),
    ("Hakka Noodles",       "Chinese",         27,  60, 150),

    # ── OTHERS ──────────────────────────────────────────────────
    ("Soup",                "Others",          25,  40, 100),
    ("Idda",                "Surat Special",   22,  20,  50),
]

# ── Real Surat Locations + Addresses ────────────────────────────
locations = [
    # (area, landmark/address, lat_approx, lng_approx)
    ("Varachha",        "Varachha Main Road, near Kapodra Char Rasta",    21.2192, 72.8711),
    ("Katargam",        "Katargam Road, opp. Katargam Bus Stand",          21.2282, 72.8354),
    ("Adajan",          "Adajan Patiya, near Bhatar Cross Road",           21.1963, 72.8019),
    ("Rander",          "Rander Road, near Rander Bridge",                 21.2345, 72.7854),
    ("Pandesara",       "Pandesara GIDC, near Pandesara Bus Stand",        21.1632, 72.8543),
    ("Udhna",           "Udhna Darwaja, Udhna Main Road",                  21.1771, 72.8472),
    ("Sarthana",        "Sarthana Nature Park Road",                       21.2378, 72.8692),
    ("Sachin",          "Sachin GIDC Main Gate, Sachin Road",              21.0895, 72.8876),
    ("Bhestan",         "Bhestan Cross Road, Canal Road",                  21.2051, 72.7832),
    ("Nanpura",         "Nanpura Main Road, near Clock Tower",             21.1965, 72.8306),
    ("Vesu",            "Vesu Circle, near Sachin Tendulkar Stadium",      21.1596, 72.7765),
    ("Ghod Dod Road",   "Ghod Dod Road, near Athwa Gate",                  21.1830, 72.8185),
    ("Chowk Bazaar",    "Chowk Bazaar, Old City Surat",                    21.1957, 72.8326),
    ("Bharthana",       "Bharthana Cross Road, NH-48",                     21.1348, 72.8012),
    ("Majura Gate",     "Majura Gate, Ring Road Surat",                    21.2038, 72.8283),
    ("Citylight",       "Citylight Road, near Citylight Circle",           21.1717, 72.7947),
    ("Pal",             "Pal Gam, Pal-Bhatha Road",                        21.1491, 72.7887),
    ("VIP Road",        "VIP Road, Vesu-Ichchhapor",                       21.1622, 72.7881),
    ("Ring Road",       "Ring Road, near Lal Darwaja",                     21.1983, 72.8308),
    ("Althan",          "Althan-Bhimrad Road, near Althan Petrol Pump",    21.1679, 72.7869),
]

# ── Vendors mapped to food categories ───────────────────────────
vendors = {
    "Surat Special": [
        "Khalid Bhai Aloo Puri", "Bapa Sitaram Centre", "Krishna Aloo Puri",
        "Jani Locho", "Surti Locho House", "Samik Khaman", "Gopal Khaman Centre",
        "Nylon Khaman Bhai", "Ponk Market Stall", "Original Fafda Bhai",
    ],
    "Gujarati": [
        "Mahalaxmi Farsan", "Shah Farsan Mart", "Gopal Stores", "Jay Shankar Snacks",
        "Rangoli Gujarati Swaad",
    ],
    "Chaat": [
        "Raj Chaat House", "Bombay Bhel Centre", "Pani Puri Wala", "Chaat Corner",
        "Sev Puri House",
    ],
    "Breakfast": [
        "Indori Poha Centre", "Poha Stall", "Breakfast Corner", "Surti Nashta",
    ],
    "Street Snack": [
        "Vada Pav Express", "Mumbai Dabeli", "Kolhapuri Corner", "Street Bites",
    ],
    "South Indian": [
        "Sagar Idli House", "Idli Palace", "Dosa Corner", "South Indian Express",
        "Chennai Tiffin",
    ],
    "Sweets": [
        "Ghari Ghar", "Surti Pedha House", "Mithai Wala", "Jalebi Corner",
    ],
    "Drinks": [
        "Cold Point", "Shake Station", "Coco House", "Lassi Centre",
        "A-One Cold Coco", "Chai Sutta Bar",
    ],
    "Fast Food": [
        "Hungry Point", "Fast Bites", "Fusion Corner", "Quick Snack",
        "Teen Junction", "College Canteen",
    ],
    "Chinese": [
        "Dragon Corner", "Chinese Express", "Manchurian Point", "Noodle House",
    ],
    "Others": [
        "Mixed Food Stall", "Street Corner", "Quick Byte",
    ],
}

# ── Build weighted food list ─────────────────────────────────────
food_items  = [f[0] for f in food_catalog]
categories  = {f[0]: f[1] for f in food_catalog}
weights     = np.array([f[2] for f in food_catalog], dtype=float)
weights    /= weights.sum()
price_range = {f[0]: (f[3], f[4]) for f in food_catalog}

# ── Rating bias: popular Surat items get higher ratings ──────────
rating_bias = {
    "Aloo Puri": [0.00, 0.03, 0.15, 0.45, 0.37],
    "Khawsa":    [0.00, 0.03, 0.15, 0.45, 0.37],
    "Rasawala Khaman": [0.01, 0.04, 0.15, 0.45, 0.35],
    "Sev Khamani": [0.01, 0.04, 0.15, 0.45, 0.35],
    "Locho":     [0.01, 0.04, 0.15, 0.45, 0.35],
    "Cheese Locho": [0.01, 0.05, 0.18, 0.42, 0.34],
    "Fafda Jalebi": [0.01, 0.04, 0.18, 0.43, 0.34],
    "Dalwala Samosa": [0.01, 0.05, 0.20, 0.42, 0.32],
    "Idli Vada": [0.01, 0.04, 0.18, 0.43, 0.34],
    "Dhokla":    [0.01, 0.05, 0.18, 0.43, 0.33],
}
default_rating = [0.02, 0.08, 0.25, 0.42, 0.23]

# ── Generate records ─────────────────────────────────────────────
N = 800

chosen_foods = np.random.choice(food_items, size=N, p=weights)

records = []
for i, food in enumerate(chosen_foods, 1):
    cat  = categories[food]
    loc  = locations[np.random.randint(0, len(locations))]
    vlist = vendors.get(cat, vendors["Others"])
    vend = np.random.choice(vlist)

    pmin, pmax = price_range[food]
    price = round(np.random.uniform(pmin, pmax), 2)

    rprob = rating_bias.get(food, default_rating)
    rating = np.random.choice([1, 2, 3, 4, 5], p=rprob)

    orders = np.random.randint(30, 600)

    records.append({
        "Transaction_ID" : "TXN%05d" % i,
        "Food_Item"      : food,
        "Category"       : cat,
        "Vendor_Name"    : vend,
        "Area"           : loc[0],
        "Address"        : loc[1],
        "Price_Rs"       : price,
        "Rating"         : rating,
        "Orders_Per_Day" : orders,
    })

df = pd.DataFrame(records)

# Verify top items
print("Top 15 Food Items by Order Count:")
print(df["Food_Item"].value_counts().head(15).to_string())
print("\nOverall Rating stats:")
print(df["Rating"].describe().round(2).to_string())
print(f"\nTotal Records   : {len(df)}")
print(f"Unique Food     : {df['Food_Item'].nunique()}")
print(f"Unique Areas    : {df['Area'].nunique()}")
print(f"Unique Vendors  : {df['Vendor_Name'].nunique()}")

# Save
CSV_OUT = "surat_street_food_new.csv"
df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")
print(f"\nSaved: {CSV_OUT}")
