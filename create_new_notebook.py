"""
Generate Surat Street Food Jupyter Notebook (NEW - User Specified Food Items).
Run once: python create_new_notebook.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    return nbf.v4.new_markdown_cell(text)

def code(src):
    return nbf.v4.new_code_cell(src)

# ────────────────────────────────────────────────────────────────
# TITLE
# ────────────────────────────────────────────────────────────────
cells.append(md("""# Surat Street Food - Data Analytics Project
## 602 - Data Analytics using Python

| Field | Details |
|---|---|
| **Subject** | 602 - Data Analytics using Python |
| **Dataset** | Surat Street Food (User-Specified Items) |
| **City** | Surat, Gujarat |
| **Tools** | Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn |
| **Records** | 800 transactions across 20 real Surat areas |
| **Food Items** | 46 items (Aloo Puri, Khawsa, Locho, Fafda, Idli Vada & more) |

---
"""))

# ────────────────────────────────────────────────────────────────
# TASK 1 - IMPORTS
# ────────────────────────────────────────────────────────────────
cells.append(md("## Task 1 - Library Imports & Configuration"))
cells.append(code("""\
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model    import LinearRegression
from sklearn.preprocessing  import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics         import (mean_squared_error, r2_score,
                                     mean_absolute_error, accuracy_score,
                                     classification_report, confusion_matrix)
from sklearn.ensemble        import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({'figure.dpi': 130, 'axes.titlesize': 14,
                     'axes.labelsize': 12, 'font.family': 'DejaVu Sans'})
sns.set_theme(style="whitegrid", palette="husl")
%matplotlib inline

print("All libraries loaded!")
print(f"Pandas    : {pd.__version__}")
print(f"NumPy     : {np.__version__}")
print(f"Matplotlib: {matplotlib.__version__}")
"""))

# ────────────────────────────────────────────────────────────────
# TASK 2 - LOAD DATA
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 2 - Load Dataset
"""))
cells.append(code("""\
df = pd.read_csv('sample_data/surat_street_food_new.csv')
print(f"Dataset loaded: {len(df)} rows x {len(df.columns)} columns")
df.head(10)
"""))

# ────────────────────────────────────────────────────────────────
# TASK 3 - DATA TYPES
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 3 - Data Types & Info
"""))
cells.append(code("""\
print("Column Data Types:")
print(df.dtypes)
print()
df.info()
"""))

# ────────────────────────────────────────────────────────────────
# TASK 4 - DATA CLEANING
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 4 - Data Cleaning

Check and remove: missing values, duplicates, invalid price/rating rows.
"""))
cells.append(code("""\
# Remove invalid values
df = df[(df['Price_Rs'] > 0) & df['Rating'].between(1, 5)].copy()
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"Shape after cleaning : {df.shape}")
print(f"Missing Values       : {df.isnull().sum().sum()}")
print(f"Duplicate Rows       : {df.duplicated().sum()}")
print()
print("Missing values per column:")
print(df.isnull().sum())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 5 - STATISTICS
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 5 - Descriptive Statistics
"""))
cells.append(code("""\
print("Statistical Summary (Numeric columns):")
df[['Price_Rs', 'Rating', 'Orders_Per_Day']].describe().round(2)
"""))

cells.append(code("""\
print("Food Category Distribution:")
print(df['Category'].value_counts().to_string())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 6 - FEATURE ENGINEERING
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 6 - Feature Engineering

New columns:
- **Value_Score** = Rating / Price * 100
- **Revenue_Est** = Price_Rs * Orders_Per_Day
- **High_Rated** = 1 if Rating >= 4 else 0 (target for ML)
- **Price_Category** = Cheap / Moderate / Expensive
"""))
cells.append(code("""\
df['Value_Score']     = (df['Rating'] / df['Price_Rs'] * 100).round(4)
df['Revenue_Est']     = (df['Price_Rs'] * df['Orders_Per_Day']).round(2)
df['High_Rated']      = (df['Rating'] >= 4).astype(int)
df['Log_Orders']      = np.log1p(df['Orders_Per_Day'])
df['Price_Category']  = pd.cut(df['Price_Rs'],
                                bins=[0, 50, 120, 9999],
                                labels=['Cheap (<Rs.50)',
                                        'Moderate (Rs.50-120)',
                                        'Expensive (>Rs.120)'])

print("New columns added!")
df[['Food_Item','Price_Rs','Rating','Value_Score','Revenue_Est',
    'High_Rated','Price_Category']].head(8)
"""))

# Pre-compute aggregates
cells.append(code("""\
# Pre-compute aggregates (used in all charts below)
food_pop      = df['Food_Item'].value_counts()
avg_rat_food  = df.groupby('Food_Item')['Rating'].mean().sort_values(ascending=False)
avg_rat_area  = df.groupby('Area')['Rating'].mean().sort_values(ascending=False)
avg_rat_cat   = df.groupby('Category')['Rating'].mean().sort_values(ascending=False)
area_pop      = df['Area'].value_counts()
cat_pop       = df['Category'].value_counts()
avg_rat_vendor= (df.groupby('Vendor_Name')['Rating']
                   .agg(['mean','count'])
                   .rename(columns={'mean':'Avg_Rating','count':'Total_Orders'})
                   .sort_values('Avg_Rating', ascending=False))

print("Aggregates ready!")
print(f"Unique Food Items : {df['Food_Item'].nunique()}")
print(f"Unique Areas      : {df['Area'].nunique()}")
print(f"Unique Vendors    : {df['Vendor_Name'].nunique()}")
print()
print("TOP 15 MOST POPULAR FOOD ITEMS:")
print(food_pop.head(15).to_string())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 7 - CHART: Food Popularity Bar
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 7 - EDA: Top 20 Food Items by Popularity (Bar Chart)
"""))
cells.append(code("""\
top20 = food_pop.head(20)

fig, ax = plt.subplots(figsize=(16, 7))
colors = plt.cm.RdYlGn(np.linspace(0.25, 0.95, len(top20)))
bars = ax.barh(top20.index[::-1], top20.values[::-1], color=colors,
               edgecolor='black', linewidth=0.5)
ax.set_xlabel('Number of Transactions', fontsize=12)
ax.set_title('Top 20 Most Popular Surat Street Food Items', fontsize=15, fontweight='bold')
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.4, bar.get_y() + bar.get_height()/2,
            str(int(w)), va='center', fontsize=9, fontweight='bold')
ax.axvline(food_pop.mean(), color='red', linestyle='--', linewidth=1.5,
           label='Average = %.1f' % food_pop.mean())
ax.legend()
plt.tight_layout()
plt.savefig('n01_food_popularity_bar.png', bbox_inches='tight', dpi=150)
plt.show()
print("Top item:", food_pop.idxmax(), "—", food_pop.max(), "orders")
"""))

# ────────────────────────────────────────────────────────────────
# TASK 8 - CHART: Pie (Top 15 + Others)
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 8 - EDA: Food Popularity Pie Chart (Top 15 + Others)
"""))
cells.append(code("""\
TOP_N = 15
top_items    = food_pop.head(TOP_N)
others_count = food_pop.iloc[TOP_N:].sum()
pie_ser      = pd.concat([top_items, pd.Series({'Others': others_count})])

fig, ax = plt.subplots(figsize=(15, 9))
colors = plt.cm.tab20(np.linspace(0, 1, len(pie_ser)))
wedges, texts, autotexts = ax.pie(
    pie_ser.values, labels=pie_ser.index,
    autopct='%1.1f%%', colors=colors, startangle=140, pctdistance=0.82,
)
for t in texts:
    t.set_fontsize(9)
for at in autotexts:
    at.set_fontsize(8)
ax.set_title('Food Popularity Distribution — Surat Street Food', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('n02_food_popularity_pie.png', bbox_inches='tight', dpi=150)
plt.show()
"""))

# ────────────────────────────────────────────────────────────────
# TASK 9 - CHART: Category Distribution
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 9 - EDA: Orders by Food Category
"""))
cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart
colors = plt.cm.Set2(np.linspace(0, 1, len(cat_pop)))
bars = axes[0].bar(cat_pop.index, cat_pop.values, color=colors, edgecolor='black')
axes[0].set_title('Orders by Food Category', fontweight='bold')
axes[0].set_xlabel('Category')
axes[0].set_ylabel('Number of Orders')
axes[0].tick_params(axis='x', rotation=45)
for bar in bars:
    h = bar.get_height()
    axes[0].text(bar.get_x()+bar.get_width()/2, h+1,
                 str(int(h)), ha='center', va='bottom', fontsize=9, fontweight='bold')

# Avg rating by category
colors2 = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(avg_rat_cat)))
axes[1].barh(avg_rat_cat.index[::-1], avg_rat_cat.values[::-1],
             color=colors2[::-1], edgecolor='black')
axes[1].set_title('Average Rating by Category', fontweight='bold')
axes[1].set_xlabel('Average Rating')
axes[1].set_xlim(0, 5.5)
for i, (idx, val) in enumerate(zip(avg_rat_cat.index[::-1], avg_rat_cat.values[::-1])):
    axes[1].text(val + 0.05, i, '%.2f' % val, va='center', fontsize=9)

plt.suptitle('Category-wise Analysis', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('n03_category_analysis.png', bbox_inches='tight', dpi=150)
plt.show()
print("Best rated category    :", avg_rat_cat.idxmax(), "(%.2f)" % avg_rat_cat.max())
print("Most ordered category  :", cat_pop.idxmax(), "(%d orders)" % cat_pop.max())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 10 - CHART: Rating Distribution
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 10 - EDA: Customer Rating Distribution
"""))
cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].hist(df['Rating'], bins=[0.5,1.5,2.5,3.5,4.5,5.5],
             edgecolor='black', color='#FF6B6B', alpha=0.85)
axes[0].set_xlabel('Rating')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Rating Distribution (Histogram)')
axes[0].set_xticks([1,2,3,4,5])

rating_counts = df['Rating'].value_counts().sort_index()
bar_colors = ['#FF6B6B','#FFB347','#FFD700','#90EE90','#4CAF50']
bars = axes[1].bar(rating_counts.index, rating_counts.values,
                   color=bar_colors, edgecolor='black')
axes[1].set_xlabel('Rating')
axes[1].set_ylabel('Count')
axes[1].set_title('Rating Counts (Bar Chart)')
axes[1].set_xticks([1,2,3,4,5])
for bar in bars:
    h = bar.get_height()
    axes[1].text(bar.get_x()+bar.get_width()/2, h+2,
                 str(int(h)), ha='center', va='bottom', fontweight='bold')

plt.suptitle('Customer Rating Analysis', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('n04_rating_distribution.png', bbox_inches='tight', dpi=150)
plt.show()
print("Mean Rating   : %.2f" % df['Rating'].mean())
print("Median Rating : %.2f" % df['Rating'].median())
print("Std Deviation : %.2f" % df['Rating'].std())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 11 - CHART: Avg Rating by Food (Top 25)
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 11 - EDA: Average Rating by Food Item (Top 25)
"""))
cells.append(code("""\
top25_rated = avg_rat_food.head(25)

fig, ax = plt.subplots(figsize=(16, 7))
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(top25_rated)))
bars = ax.bar(range(len(top25_rated)), top25_rated.values,
              color=colors, edgecolor='black')
ax.axhline(df['Rating'].mean(), color='red', linestyle='--', linewidth=2,
           label='Overall Avg: %.2f' % df['Rating'].mean())
ax.set_xticks(range(len(top25_rated)))
ax.set_xticklabels(top25_rated.index, rotation=55, ha='right', fontsize=9)
ax.set_ylabel('Average Rating')
ax.set_title('Average Rating by Food Item — Top 25', fontsize=14, fontweight='bold')
ax.set_ylim(0, 5.8)
ax.legend()
plt.tight_layout()
plt.savefig('n05_avg_rating_food.png', bbox_inches='tight', dpi=150)
plt.show()
print("Highest rated : %s (%.2f)" % (avg_rat_food.idxmax(), avg_rat_food.max()))
"""))

# ────────────────────────────────────────────────────────────────
# TASK 12 - CHART: Area (Location) Popularity
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 12 - EDA: Surat Area-wise Popularity
"""))
cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Orders by area
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(area_pop)))
bars = axes[0].barh(area_pop.index[::-1], area_pop.values[::-1],
                    color=colors[::-1], edgecolor='black')
axes[0].set_xlabel('Number of Transactions')
axes[0].set_title('Transactions by Surat Area', fontweight='bold')
for bar in bars:
    w = bar.get_width()
    axes[0].text(w + 0.3, bar.get_y() + bar.get_height()/2,
                 str(int(w)), va='center', fontsize=8, fontweight='bold')

# Avg Rating by area
axes[1].barh(avg_rat_area.index[::-1], avg_rat_area.values[::-1],
             color=plt.cm.plasma(np.linspace(0.3, 0.9, len(avg_rat_area)))[::-1],
             edgecolor='black')
axes[1].set_xlabel('Average Rating')
axes[1].set_title('Average Rating by Surat Area', fontweight='bold')
axes[1].set_xlim(0, 5.5)
for i, (idx, val) in enumerate(zip(avg_rat_area.index[::-1], avg_rat_area.values[::-1])):
    axes[1].text(val + 0.05, i, '%.2f' % val, va='center', fontsize=8)

plt.suptitle('Location-wise Street Food Analysis — Surat', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('n06_area_analysis.png', bbox_inches='tight', dpi=150)
plt.show()

print("Most popular area  :", area_pop.idxmax(), "(%d)" % area_pop.max())
print("Highest rated area :", avg_rat_area.idxmax(), "(%.2f)" % avg_rat_area.max())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 13 - CHART: Price Distribution
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 13 - EDA: Price Distribution
"""))
cells.append(code("""\
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Histogram
axes[0].hist(df['Price_Rs'], bins=25, color='#3498DB', edgecolor='black', alpha=0.85)
axes[0].set_xlabel('Price (Rs.)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Price Distribution')

# Box plot
axes[1].boxplot(df['Price_Rs'], patch_artist=True,
                boxprops=dict(facecolor='#3498DB', color='navy'),
                medianprops=dict(color='red', linewidth=2))
axes[1].set_ylabel('Price (Rs.)')
axes[1].set_title('Price Box Plot')

# Price category pie
pc = df['Price_Category'].value_counts()
axes[2].pie(pc.values, labels=pc.index, autopct='%1.1f%%',
            colors=['#2ECC71','#F39C12','#E74C3C'], startangle=90)
axes[2].set_title('Price Category Split')

plt.suptitle('Price Analysis — Surat Street Food', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('n07_price_distribution.png', bbox_inches='tight', dpi=150)
plt.show()

print("Min   : Rs.%.2f" % df['Price_Rs'].min())
print("Max   : Rs.%.2f" % df['Price_Rs'].max())
print("Mean  : Rs.%.2f" % df['Price_Rs'].mean())
print("Median: Rs.%.2f" % df['Price_Rs'].median())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 14 - CHART: Avg Price by Category
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 14 - EDA: Average Price by Category
"""))
cells.append(code("""\
avg_price_cat = df.groupby('Category')['Price_Rs'].mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 6))
colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(avg_price_cat)))
bars = ax.bar(avg_price_cat.index, avg_price_cat.values,
              color=colors[::-1], edgecolor='black')
ax.set_xlabel('Category')
ax.set_ylabel('Average Price (Rs.)')
ax.set_title('Average Price by Food Category', fontsize=14, fontweight='bold')
ax.tick_params(axis='x', rotation=45)
ax.axhline(df['Price_Rs'].mean(), color='blue', linestyle='--',
           label='Overall Avg: Rs.%.2f' % df['Price_Rs'].mean())
ax.legend()
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x()+bar.get_width()/2, h+1, 'Rs.%.0f' % h,
            ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('n08_avg_price_category.png', bbox_inches='tight', dpi=150)
plt.show()
print(avg_price_cat.round(2).to_string())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 15 - CHART: Best Value for Money
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 15 - EDA: Best Value for Money (Top 20)
"""))
cells.append(code("""\
val_df = df.groupby('Food_Item').agg(
    Avg_Price=('Price_Rs','mean'), Avg_Rating=('Rating','mean')
).round(2)
val_df['Value_Score'] = (val_df['Avg_Rating'] / val_df['Avg_Price'] * 100).round(3)
val_df = val_df.sort_values('Value_Score', ascending=False)
top20_val = val_df.head(20)

fig, ax = plt.subplots(figsize=(15, 7))
colors = plt.cm.Greens(np.linspace(0.3, 0.9, len(top20_val)))
ax.bar(range(len(top20_val)), top20_val['Value_Score'],
       color=colors, edgecolor='black')
ax.set_xticks(range(len(top20_val)))
ax.set_xticklabels(top20_val.index, rotation=55, ha='right', fontsize=9)
ax.set_ylabel('Value Score (Rating/Price x 100)')
ax.set_title('Best Value for Money — Top 20 Items', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('n09_best_value.png', bbox_inches='tight', dpi=150)
plt.show()
print("Top 10 Best Value Items:")
print(top20_val.head(10).round(3).to_string())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 16 - CHART: Vendor Rating
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 16 - EDA: Top 20 Vendors by Average Rating
"""))
cells.append(code("""\
top20_v = avg_rat_vendor[avg_rat_vendor['Total_Orders'] >= 5].head(20)

fig, ax = plt.subplots(figsize=(12, 8))
colors = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(top20_v)))
bars = ax.barh(top20_v.index[::-1], top20_v['Avg_Rating'].values[::-1],
               color=colors[::-1], edgecolor='black')
ax.set_xlabel('Average Rating')
ax.set_title('Top 20 Vendors by Average Rating', fontsize=14, fontweight='bold')
ax.set_xlim(0, 5.8)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.05, bar.get_y()+bar.get_height()/2,
            '%.2f' % w, va='center', fontsize=9)
plt.tight_layout()
plt.savefig('n10_vendor_rating.png', bbox_inches='tight', dpi=150)
plt.show()
print(top20_v.to_string())
"""))

# ────────────────────────────────────────────────────────────────
# TASK 17 - CHART: Popularity vs Rating Scatter
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 17 - EDA: Popularity vs Rating (Scatter)
"""))
cells.append(code("""\
pop_rat = df.groupby('Food_Item').agg(
    Popularity=('Transaction_ID','count'), Avg_Rating=('Rating','mean')
).reset_index()

fig, ax = plt.subplots(figsize=(14, 8))
sc = ax.scatter(pop_rat['Popularity'], pop_rat['Avg_Rating'],
                s=pop_rat['Popularity'] * 5,
                c=pop_rat['Avg_Rating'], cmap='RdYlGn',
                alpha=0.75, edgecolors='black', linewidths=0.5)
plt.colorbar(sc, ax=ax, label='Average Rating')

# Label top 10 popular items
top10 = pop_rat.nlargest(10, 'Popularity')
for _, row in top10.iterrows():
    ax.annotate(row['Food_Item'],
                (row['Popularity'], row['Avg_Rating']),
                fontsize=8, ha='center', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.6))

ax.set_xlabel('Popularity (Number of Transactions)')
ax.set_ylabel('Average Rating')
ax.set_title('Popularity vs Rating — Surat Street Food', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('n11_popularity_vs_rating.png', bbox_inches='tight', dpi=150)
plt.show()
corr = pop_rat['Popularity'].corr(pop_rat['Avg_Rating'])
print("Pearson Correlation: %.4f" % corr)
"""))

# ────────────────────────────────────────────────────────────────
# TASK 18 - CHART: Heatmap Area x Category
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 18 - EDA: Heatmap — Food Category vs Surat Area
"""))
cells.append(code("""\
pivot = df.pivot_table(index='Area', columns='Category',
                       values='Orders_Per_Day', aggfunc='mean').round(1)

fig, ax = plt.subplots(figsize=(16, 9))
sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlOrRd',
            linewidths=0.4, ax=ax, annot_kws={'size': 9})
ax.set_title('Average Orders/Day — Area  x  Category Heatmap',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Food Category')
ax.set_ylabel('Surat Area')
plt.tight_layout()
plt.savefig('n12_heatmap_area_category.png', bbox_inches='tight', dpi=150)
plt.show()
"""))

# ────────────────────────────────────────────────────────────────
# TASK 19 - CHART: Summary Dashboard
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 19 - Summary Dashboard (6-Panel)
"""))
cells.append(code("""\
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Surat Street Food Analysis — Summary Dashboard',
             fontsize=18, fontweight='bold')

# P1: Top 10 Popular Items
t10 = food_pop.head(10)
axes[0,0].barh(t10.index[::-1], t10.values[::-1],
               color=plt.cm.RdYlGn(np.linspace(0.3,0.9,10)))
axes[0,0].set_title('Top 10 Popular Items')
axes[0,0].set_xlabel('Transactions')

# P2: Rating Distribution
rc = df['Rating'].value_counts().sort_index()
axes[0,1].bar(rc.index, rc.values,
              color=['#FF6B6B','#FFB347','#FFD700','#90EE90','#4CAF50'],
              edgecolor='black')
axes[0,1].set_title('Rating Distribution')
axes[0,1].set_xticks([1,2,3,4,5])

# P3: Category Orders
axes[0,2].bar(cat_pop.index, cat_pop.values,
              color=plt.cm.Set2(np.linspace(0,1,len(cat_pop))),
              edgecolor='black')
axes[0,2].set_title('Orders by Category')
axes[0,2].tick_params(axis='x', rotation=45)

# P4: Top 5 Areas
a5 = area_pop.head(5)
axes[1,0].bar(a5.index, a5.values,
              color=plt.cm.Paired(np.linspace(0,1,5)), edgecolor='black')
axes[1,0].set_title('Top 5 Areas')
axes[1,0].tick_params(axis='x', rotation=35)

# P5: Top 5 Rated Items
t5r = avg_rat_food.head(5)
axes[1,1].bar(t5r.index, t5r.values,
              color=plt.cm.RdYlGn(np.linspace(0.4,0.9,5)), edgecolor='black')
axes[1,1].set_title('Top 5 Rated Items')
axes[1,1].tick_params(axis='x', rotation=30)
axes[1,1].set_ylim(0, 5.5)

# P6: Price Distribution
axes[1,2].hist(df['Price_Rs'], bins=15, color='#3498DB', edgecolor='black', alpha=0.85)
axes[1,2].set_title('Price Distribution')
axes[1,2].set_xlabel('Price (Rs.)')

plt.tight_layout()
plt.savefig('n13_dashboard.png', bbox_inches='tight', dpi=150)
plt.show()
print("Dashboard saved!")
"""))

# ────────────────────────────────────────────────────────────────
# TASK 20 - CORRELATION HEATMAP
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 20 - Correlation Heatmap
"""))
cells.append(code("""\
le_food  = LabelEncoder()
le_area  = LabelEncoder()
le_cat   = LabelEncoder()
le_vend  = LabelEncoder()

df['Food_Enc']  = le_food.fit_transform(df['Food_Item'])
df['Area_Enc']  = le_area.fit_transform(df['Area'])
df['Cat_Enc']   = le_cat.fit_transform(df['Category'])
df['Vendor_Enc']= le_vend.fit_transform(df['Vendor_Name'])

corr_cols = ['Price_Rs','Rating','Orders_Per_Day','Value_Score',
             'Revenue_Est','Food_Enc','Area_Enc','Cat_Enc']
corr_m = df[corr_cols].corr().round(2)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_m, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, ax=ax, annot_kws={'size': 10})
ax.set_title('Correlation Heatmap — Surat Street Food Dataset',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('n14_correlation_heatmap.png', bbox_inches='tight', dpi=150)
plt.show()
print("Key Correlations:")
print("  Price vs Revenue_Est  :", corr_m.loc['Price_Rs','Revenue_Est'])
print("  Rating vs Value_Score :", corr_m.loc['Rating','Value_Score'])
"""))

# ────────────────────────────────────────────────────────────────
# TASK 21 - LINEAR REGRESSION
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 21 - ML: Linear Regression (Price -> Orders Per Day)

**Goal:** Can price predict daily orders?
"""))
cells.append(code("""\
X_r = df[['Price_Rs']].values
y_r = df['Orders_Per_Day'].values

X_tr, X_te, y_tr, y_te = train_test_split(X_r, y_r, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_tr, y_tr)
y_pr = lr.predict(X_te)

mae  = mean_absolute_error(y_te, y_pr)
rmse = np.sqrt(mean_squared_error(y_te, y_pr))
r2   = r2_score(y_te, y_pr)

print("=" * 42)
print("  LINEAR REGRESSION RESULTS")
print("=" * 42)
print("  Coefficient : %.4f" % lr.coef_[0])
print("  Intercept   : %.4f" % lr.intercept_)
print("  MAE         : %.2f" % mae)
print("  RMSE        : %.2f" % rmse)
print("  R^2 Score   : %.4f" % r2)
print("=" * 42)
"""))
cells.append(code("""\
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(X_te, y_te, color='#3498DB', alpha=0.6,
           label='Actual', edgecolors='navy', s=40)
x_line = np.linspace(X_te.min(), X_te.max(), 100).reshape(-1,1)
ax.plot(x_line, lr.predict(x_line), color='red', linewidth=2, label='Regression Line')
ax.set_xlabel('Price (Rs.)')
ax.set_ylabel('Orders Per Day')
ax.set_title('Linear Regression: Price vs Orders Per Day', fontweight='bold')
ax.legend()
ax.text(0.05, 0.85, 'R^2 = %.4f\\nRMSE = %.2f' % (r2, rmse),
        transform=ax.transAxes, fontsize=12,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
plt.tight_layout()
plt.savefig('n15_linear_regression.png', bbox_inches='tight', dpi=150)
plt.show()
"""))

# ────────────────────────────────────────────────────────────────
# TASK 22 - CLASSIFICATION
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Task 22 - ML: Random Forest Classifier (Predict High Rating)

**Goal:** Predict whether a food item gets High Rating (>=4) or Low Rating (<4).
"""))
cells.append(code("""\
features = ['Price_Rs','Orders_Per_Day','Food_Enc','Area_Enc','Cat_Enc']
X_c = df[features].values
y_c = df['High_Rated'].values

X_tc, X_ec, y_tc, y_ec = train_test_split(
    X_c, y_c, test_size=0.2, random_state=42, stratify=y_c)

rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
rf.fit(X_tc, y_tc)
y_pc = rf.predict(X_ec)

acc = accuracy_score(y_ec, y_pc)
print("Accuracy : %.2f%%" % (acc * 100))
print()
print("Classification Report:")
print(classification_report(y_ec, y_pc,
      target_names=['Low Rating (1-3)', 'High Rating (4-5)']))
"""))
cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

cm = confusion_matrix(y_ec, y_pc)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low (1-3)','High (4-5)'],
            yticklabels=['Low (1-3)','High (4-5)'], ax=axes[0])
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')
axes[0].set_title('Confusion Matrix\\nAccuracy: %.1f%%' % (acc*100), fontweight='bold')

imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True)
axes[1].barh(imp.index, imp.values,
             color=plt.cm.RdYlGn(np.linspace(0.3,0.9,len(imp))))
axes[1].set_xlabel('Importance Score')
axes[1].set_title('Feature Importance (Random Forest)', fontweight='bold')

plt.suptitle('Classification: Predicting High-Rated Food', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('n16_classification.png', bbox_inches='tight', dpi=150)
plt.show()
"""))

# ────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Final Summary
"""))
cells.append(code("""\
print("=" * 58)
print("  SURAT STREET FOOD ANALYSIS - FINAL SUMMARY")
print("=" * 58)

summary_lines = [
    "",
    "  DATASET INFO:",
    "    Records      : %d transactions" % len(df),
    "    Food Items   : %d unique items" % df['Food_Item'].nunique(),
    "    Categories   : %d" % df['Category'].nunique(),
    "    Vendors      : %d" % df['Vendor_Name'].nunique(),
    "    Surat Areas  : %d real locations" % df['Area'].nunique(),
    "",
    "  RATINGS:",
    "    Overall Avg Rating : %.2f / 5.0" % df['Rating'].mean(),
    "    Avg Price          : Rs.%.2f" % df['Price_Rs'].mean(),
    "",
    "  TOP PERFORMERS:",
    "    Most Popular Item  : %s (%d txn)" % (food_pop.idxmax(), food_pop.max()),
    "    Highest Rated      : %s (%.2f stars)" % (avg_rat_food.idxmax(), avg_rat_food.max()),
    "    Best Value         : %s (Score: %.3f)" % (val_df['Value_Score'].idxmax(), val_df['Value_Score'].max()),
    "    Top Area           : %s (%d txn)" % (area_pop.idxmax(), area_pop.max()),
    "",
    "  ML RESULTS:",
    "    Regression R^2      : %.4f" % r2,
    "    Classifier Accuracy : %.2f%%" % (acc * 100),
    "",
]
for line in summary_lines:
    print(line)

print("=" * 58)
print("  ALL 22 TASKS COMPLETED SUCCESSFULLY!")
print("=" * 58)
print()
print("Charts saved:")
charts = [
    "n01_food_popularity_bar.png   - Top 20 popular items",
    "n02_food_popularity_pie.png   - Pie chart (Top 15 + Others)",
    "n03_category_analysis.png     - Category orders & ratings",
    "n04_rating_distribution.png   - Customer rating distribution",
    "n05_avg_rating_food.png       - Avg rating by food (Top 25)",
    "n06_area_analysis.png         - Surat area-wise analysis",
    "n07_price_distribution.png    - Price histogram & box plot",
    "n08_avg_price_category.png    - Avg price by category",
    "n09_best_value.png            - Best value for money",
    "n10_vendor_rating.png         - Top vendor ratings",
    "n11_popularity_vs_rating.png  - Popularity vs rating scatter",
    "n12_heatmap_area_category.png - Area x Category heatmap",
    "n13_dashboard.png             - 6-panel summary dashboard",
    "n14_correlation_heatmap.png   - Correlation heatmap",
    "n15_linear_regression.png     - Linear regression (ML)",
    "n16_classification.png        - Random forest classifier (ML)",
]
for c in charts:
    print("  " + c)
"""))

# ── Assemble & write ─────────────────────────────────────────────
nb.cells = cells
OUT = 'Surat_Street_Food_NEW.ipynb'
with open(OUT, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print(f"Notebook written: {OUT}")
