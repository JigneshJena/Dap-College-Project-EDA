# -*- coding: utf-8 -*-
"""
====================================================================
  DATA ANALYTICS USING PYTHON - DAP PROJECT
  Subject: Street Food Popularity & Customer Rating Analysis
  City   : Surat, Gujarat
  Course : 602 - Data Analytics using Python
====================================================================
"""

import sys
import io
# Force UTF-8 output so special symbols print correctly on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend (avoids display errors)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_squared_error, r2_score,
                             mean_absolute_error, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------
# Global Plot Settings
# ----------------------------------------------------------------
plt.rcParams.update({
    'figure.dpi': 150,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'font.family': 'DejaVu Sans',
})
sns.set_theme(style="whitegrid", palette="husl")


def separator(title):
    bar = "=" * 65
    print("\n" + bar)
    print("  " + title)
    print(bar)


# ================================================================
# TASK 1 - Load Dataset
# ================================================================
separator("TASK 1 | LOAD DATASET")

CSV_FILE = 'sample_data/surat_street_food_new.csv'

try:
    df = pd.read_csv(CSV_FILE)
    print("[OK] Loaded '%s' -- %d rows, %d columns" % (CSV_FILE, len(df), len(df.columns)))
except FileNotFoundError:
    print("[!] '%s' not found. Generating synthetic dataset..." % CSV_FILE)
    np.random.seed(42)
    locations = ['Varachha','Katargam','Adajan','Rander','Pandesara',
                 'Udhna','Sarthana','Sachin','Kaparada','Bhestan',
                 'Nanpura','Vesu','Ghod Dod Rd','Chowk Bazaar','Bharthana']
    food_items = ['Aloo Puri','Locho','Khaman','Fafda Jalebi','Poha',
                  'Idli Sambar','Dhokla','Pakoda','Pani Puri','Bhel Puri',
                  'Dabeli','Pav Bhaji','Vada Pav','Samosa','Jalebi',
                  'Chicken Biryani','Anda Ghotala','Mutton Nihari','Fish Fry',
                  'Egg Roll','Ghari','Lassi','Masala Chai']
    vendors = ['Khalid Bhai','Jani Locho','Samik Khaman','Gopal Khaman',
               'Raj Dabeli','Bhai Bhai','Khichu Ghar','Jalaram Locho',
               'Indori Poha','Bapji Fafda']
    n = 500
    df = pd.DataFrame({
        'Transaction_ID': ['TXN%05d' % i for i in range(1, n + 1)],
        'Food_Item'     : np.random.choice(food_items, n),
        'Vendor_Name'   : np.random.choice(vendors, n),
        'Location'      : np.random.choice(locations, n),
        'Price'         : np.round(np.random.uniform(20, 200, n), 2),
        'Rating'        : np.random.choice([1,2,3,4,5], n,
                           p=[0.02, 0.08, 0.25, 0.45, 0.20]),
        'Orders_Per_Day': np.random.randint(20, 500, n),
    })
    df.to_csv(CSV_FILE, index=False)
    print("[OK] Synthetic dataset saved to '%s'" % CSV_FILE)


# ================================================================
# TASK 2 - Data Cleaning & Overview
# ================================================================
separator("TASK 2 | DATA CLEANING & OVERVIEW")

df = df[(df['Price'] > 0) & df['Rating'].between(1, 5)].copy()
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print("\n[2.1] Shape      : %s" % str(df.shape))
print("[2.2] Missing Val:\n%s" % df.isnull().sum().to_string())
print("\n[2.3] Duplicates : %d" % df.duplicated().sum())
print("\n[2.4] Data Types :\n%s" % df.dtypes.to_string())


# ================================================================
# TASK 3 - Descriptive Statistics
# ================================================================
separator("TASK 3 | DESCRIPTIVE STATISTICS")

print("\n[3.1] Statistical Summary:")
print(df.describe().round(2).to_string())
print("\n[3.2] First 10 Rows:")
print(df.head(10).to_string())


# ================================================================
# TASK 4 - Feature Engineering
# ================================================================
separator("TASK 4 | FEATURE ENGINEERING")

df['Value_Score']  = (df['Rating'] / df['Price'] * 100).round(4)
df['Revenue_Est']  = (df['Price'] * df['Orders_Per_Day']).round(2)
df['High_Rated']   = (df['Rating'] >= 4).astype(int)
df['Log_Orders']   = np.log1p(df['Orders_Per_Day'])

print("[4.1] New columns added: Value_Score, Revenue_Est, High_Rated, Log_Orders")
print(df[['Food_Item', 'Price', 'Rating', 'Value_Score', 'Revenue_Est']].head().to_string())

# Pre-compute aggregates
food_popularity   = df['Food_Item'].value_counts()
avg_rating_food   = df.groupby('Food_Item')['Rating'].mean().sort_values(ascending=False)
avg_rating_vendor = (df.groupby('Vendor_Name')['Rating']
                       .agg(['mean', 'count'])
                       .rename(columns={'mean': 'Average Rating', 'count': 'Total Orders'})
                       .sort_values('Average Rating', ascending=False))
location_pop      = df['Location'].value_counts()


# ================================================================
# TASK 5 - EDA: Food Popularity Pie Chart
# ================================================================
separator("TASK 5 | EDA - FOOD POPULARITY (PIE CHART)")

TOP_N = 25
top_items    = food_popularity.head(TOP_N)
others_count = food_popularity.iloc[TOP_N:].sum()
pie_series   = pd.concat([top_items, pd.Series({'Others': others_count})])

fig, ax = plt.subplots(figsize=(16, 9))
colors = plt.cm.Set3(np.linspace(0, 1, len(pie_series)))
wedges, texts, autotexts = ax.pie(
    pie_series.values,
    labels=pie_series.index,
    autopct='%1.1f%%',
    colors=colors,
    startangle=90,
    pctdistance=0.85,
)
for t in autotexts:
    t.set_fontsize(7)
ax.set_title('Most Popular Street Food Items in Surat (Top 25)',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('7_food_popularity_pie.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 7_food_popularity_pie.png")
print("     Unique items    : %d" % df['Food_Item'].nunique())
print("     Most popular    : %s (%d orders)" % (food_popularity.idxmax(), food_popularity.max()))


# ================================================================
# TASK 6 - EDA: Rating Distribution Histogram
# ================================================================
separator("TASK 6 | EDA - RATING DISTRIBUTION")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].hist(df['Rating'], bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
             edgecolor='black', color='#FF6B6B', alpha=0.85)
axes[0].set_xlabel('Rating')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Rating Distribution (Histogram)')
axes[0].set_xticks([1, 2, 3, 4, 5])

rating_counts = df['Rating'].value_counts().sort_index()
bar_colors = ['#FF6B6B', '#FFB347', '#FFD700', '#90EE90', '#4CAF50']
bars = axes[1].bar(rating_counts.index, rating_counts.values,
                   color=bar_colors, edgecolor='black')
axes[1].set_xlabel('Rating')
axes[1].set_ylabel('Count')
axes[1].set_title('Rating Counts (Bar Chart)')
axes[1].set_xticks([1, 2, 3, 4, 5])
for bar in bars:
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1,
                 str(int(h)), ha='center', va='bottom', fontweight='bold')

plt.suptitle('Customer Rating Analysis', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('8_rating_histogram.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 8_rating_histogram.png")
print("     Mean Rating   : %.2f" % df['Rating'].mean())
print("     Median Rating : %.2f" % df['Rating'].median())
print("     Std Deviation : %.2f" % df['Rating'].std())


# ================================================================
# TASK 7 - EDA: Top 5 Most Popular Items
# ================================================================
separator("TASK 7 | EDA - TOP 5 MOST POPULAR ITEMS")

top5 = food_popularity.head(5)
fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 5))
bars = ax.barh(top5.index[::-1], top5.values[::-1], color=colors, edgecolor='black')
ax.set_xlabel('Number of Orders')
ax.set_title('Top 5 Most Popular Street Food Items in Surat', fontweight='bold')
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.2, bar.get_y() + bar.get_height() / 2,
            str(int(w)), va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('9_top5_popular.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 9_top5_popular.png")
for i, (item, cnt) in enumerate(top5.items(), 1):
    print("     %d. %-30s -- %d orders (%.1f%%)" % (i, item, cnt, cnt/len(df)*100))


# ================================================================
# TASK 8 - EDA: Avg Rating by Food Item (Top 30)
# ================================================================
separator("TASK 8 | EDA - AVERAGE RATING BY FOOD ITEM (Top 30)")

top30_rated = avg_rating_food.head(30)
fig, ax = plt.subplots(figsize=(16, 7))
cmap_colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(top30_rated)))
ax.bar(range(len(top30_rated)), top30_rated.values,
       color=cmap_colors, edgecolor='black')
ax.axhline(df['Rating'].mean(), color='red', linestyle='--', linewidth=2,
           label='Overall Avg: %.2f' % df['Rating'].mean())
ax.set_xticks(range(len(top30_rated)))
ax.set_xticklabels(top30_rated.index, rotation=60, ha='right', fontsize=9)
ax.set_ylabel('Average Rating')
ax.set_title('Average Rating by Food Item (Top 30)', fontweight='bold')
ax.set_ylim(0, 5.8)
ax.legend()
plt.tight_layout()
plt.savefig('10_avg_rating_food.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 10_avg_rating_food.png")
print("     Highest rated : %s (%.2f)" % (avg_rating_food.idxmax(), avg_rating_food.max()))
print("     Lowest rated  : %s (%.2f)" % (avg_rating_food.idxmin(), avg_rating_food.min()))


# ================================================================
# TASK 9 - EDA: Avg Rating by Vendor
# ================================================================
separator("TASK 9 | EDA - AVERAGE RATING BY VENDOR")

fig, ax = plt.subplots(figsize=(12, 7))
cmap_colors = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(avg_rating_vendor)))
bars = ax.barh(avg_rating_vendor.index[::-1],
               avg_rating_vendor['Average Rating'].values[::-1],
               color=cmap_colors[::-1], edgecolor='black')
ax.set_xlabel('Average Rating')
ax.set_title('Average Rating by Vendor', fontweight='bold')
ax.set_xlim(0, 5.8)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.05, bar.get_y() + bar.get_height() / 2,
            '%.2f' % w, va='center', fontsize=9)
plt.tight_layout()
plt.savefig('11_avg_rating_vendor.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 11_avg_rating_vendor.png")
print(avg_rating_vendor.round(2).to_string())


# ================================================================
# TASK 10 - EDA: Popularity vs Rating Scatter
# ================================================================
separator("TASK 10 | EDA - POPULARITY VS RATING (Scatter)")

pop_rating = df.groupby('Food_Item').agg(
    Popularity=('Transaction_ID', 'count'),
    Avg_Rating=('Rating', 'mean')
).reset_index()

fig, ax = plt.subplots(figsize=(14, 7))
sc = ax.scatter(pop_rating['Popularity'], pop_rating['Avg_Rating'],
                s=pop_rating['Popularity'] * 3,
                c=pop_rating['Avg_Rating'], cmap='RdYlGn',
                alpha=0.7, edgecolors='black', linewidths=0.5)
plt.colorbar(sc, ax=ax, label='Average Rating')
ax.set_xlabel('Popularity (Number of Orders)')
ax.set_ylabel('Average Rating')
ax.set_title('Popularity vs Rating Analysis', fontweight='bold')
plt.tight_layout()
plt.savefig('12_popularity_vs_rating.png', bbox_inches='tight')
plt.close()
corr = pop_rating['Popularity'].corr(pop_rating['Avg_Rating'])
print("[OK] Saved: 12_popularity_vs_rating.png")
print("     Pearson Correlation (Popularity x Rating) : %.4f" % corr)


# ================================================================
# TASK 11 - EDA: Price Distribution
# ================================================================
separator("TASK 11 | EDA - PRICE DISTRIBUTION")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].hist(df['Price'], bins=20, edgecolor='black', color='#3498DB', alpha=0.8)
axes[0].set_xlabel('Price (Rs.)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Price Distribution (Histogram)')

axes[1].boxplot(df['Price'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='#3498DB', color='navy'),
                medianprops=dict(color='red', linewidth=2))
axes[1].set_ylabel('Price (Rs.)')
axes[1].set_title('Price Distribution (Box Plot)')

plt.suptitle('Price Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('13_price_distribution.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 13_price_distribution.png")
print("     Min  : Rs.%.2f" % df['Price'].min())
print("     Max  : Rs.%.2f" % df['Price'].max())
print("     Mean : Rs.%.2f" % df['Price'].mean())
print("     Std  : Rs.%.2f" % df['Price'].std())


# ================================================================
# TASK 12 - EDA: Most Expensive Items (Top 20)
# ================================================================
separator("TASK 12 | EDA - MOST EXPENSIVE ITEMS (Top 20)")

avg_price_food   = df.groupby('Food_Item')['Price'].mean().sort_values(ascending=False)
top20_expensive  = avg_price_food.head(20)

fig, ax = plt.subplots(figsize=(14, 7))
cmap_colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(top20_expensive)))
ax.bar(range(len(top20_expensive)), top20_expensive.values,
       color=cmap_colors, edgecolor='black')
ax.axhline(df['Price'].mean(), color='blue', linestyle='--', linewidth=2,
           label='Overall Avg: Rs.%.2f' % df['Price'].mean())
ax.set_xticks(range(len(top20_expensive)))
ax.set_xticklabels(top20_expensive.index, rotation=55, ha='right', fontsize=9)
ax.set_ylabel('Average Price (Rs.)')
ax.set_title('Top 20 Most Expensive Street Food Items', fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('14_most_expensive.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 14_most_expensive.png")
print(top20_expensive.round(2).to_string())


# ================================================================
# TASK 13 - EDA: Best Value for Money (Top 20)
# ================================================================
separator("TASK 13 | EDA - BEST VALUE FOR MONEY (Top 20)")

value_df = df.groupby('Food_Item').agg(
    Avg_Price=('Price', 'mean'),
    Avg_Rating=('Rating', 'mean')
).round(2)
value_df['Value_Score'] = (value_df['Avg_Rating'] / value_df['Avg_Price'] * 100).round(3)
value_df = value_df.sort_values('Value_Score', ascending=False)
top20_val = value_df.head(20)

fig, ax = plt.subplots(figsize=(14, 7))
cmap_colors = plt.cm.Greens(np.linspace(0.3, 0.9, len(top20_val)))
ax.bar(range(len(top20_val)), top20_val['Value_Score'],
       color=cmap_colors, edgecolor='black')
ax.set_xticks(range(len(top20_val)))
ax.set_xticklabels(top20_val.index, rotation=55, ha='right', fontsize=9)
ax.set_ylabel('Value Score (Rating / Price x 100)')
ax.set_title('Best Value for Money -- Top 20 Items', fontweight='bold')
plt.tight_layout()
plt.savefig('15_best_value.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 15_best_value.png")
print("\nTop 10 Best Value Items:")
print(top20_val.head(10).to_string())


# ================================================================
# TASK 14 - EDA: Popularity by Location
# ================================================================
separator("TASK 14 | EDA - POPULARITY BY LOCATION")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Order count
cmap_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(location_pop)))
bars = axes[0].bar(location_pop.index, location_pop.values,
                   color=cmap_colors, edgecolor='black')
axes[0].set_xlabel('Location')
axes[0].set_ylabel('Number of Orders')
axes[0].set_title('Order Count by Location')
axes[0].tick_params(axis='x', rotation=55)
for bar in bars:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                 str(int(h)), ha='center', va='bottom', fontsize=8)

# Avg rating
loc_rating = df.groupby('Location')['Rating'].mean().sort_values(ascending=False)
axes[1].barh(loc_rating.index[::-1], loc_rating.values[::-1],
             color=plt.cm.plasma(np.linspace(0.3, 0.9, len(loc_rating))),
             edgecolor='black')
axes[1].set_xlabel('Average Rating')
axes[1].set_title('Average Rating by Location')
axes[1].set_xlim(0, 5.5)

plt.suptitle('Location-wise Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('16_location_popularity.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 16_location_popularity.png")
print("\nOrder Count by Location:")
print(location_pop.to_string())
print("\nAverage Rating by Location:")
print(loc_rating.round(2).to_string())


# ================================================================
# TASK 15 - Summary Dashboard (6-Panel)
# ================================================================
separator("TASK 15 | SUMMARY DASHBOARD (6-Panel Chart)")

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Street Food Analysis Dashboard - Surat City',
             fontsize=18, fontweight='bold')

# Panel 1
top5 = food_popularity.head(5)
axes[0, 0].barh(top5.index[::-1], top5.values[::-1],
                color=plt.cm.Set2(np.linspace(0, 1, 5)))
axes[0, 0].set_title('Top 5 Popular Items')
axes[0, 0].set_xlabel('Orders')

# Panel 2
rc = df['Rating'].value_counts().sort_index()
axes[0, 1].bar(rc.index, rc.values,
               color=['#FF6B6B','#FFB347','#FFD700','#90EE90','#4CAF50'],
               edgecolor='black')
axes[0, 1].set_title('Rating Distribution')
axes[0, 1].set_xlabel('Rating')
axes[0, 1].set_ylabel('Count')
axes[0, 1].set_xticks([1, 2, 3, 4, 5])

# Panel 3
axes[0, 2].hist(df['Price'], bins=15, edgecolor='black', color='#3498DB', alpha=0.8)
axes[0, 2].set_title('Price Distribution')
axes[0, 2].set_xlabel('Price (Rs.)')
axes[0, 2].set_ylabel('Frequency')

# Panel 4
loc5 = location_pop.head(5)
axes[1, 0].bar(loc5.index, loc5.values,
               color=plt.cm.Paired(np.linspace(0, 1, 5)), edgecolor='black')
axes[1, 0].set_title('Top 5 Locations')
axes[1, 0].set_xlabel('Location')
axes[1, 0].set_ylabel('Orders')
axes[1, 0].tick_params(axis='x', rotation=35)

# Panel 5
top5r = avg_rating_food.head(5)
axes[1, 1].bar(top5r.index, top5r.values,
               color=plt.cm.RdYlGn(np.linspace(0.3, 0.9, 5)), edgecolor='black')
axes[1, 1].set_title('Top 5 Rated Items')
axes[1, 1].set_xlabel('Food Item')
axes[1, 1].set_ylabel('Avg Rating')
axes[1, 1].tick_params(axis='x', rotation=30)
axes[1, 1].set_ylim(0, 5.5)

# Panel 6
vp5 = avg_rating_vendor.head(5)
axes[1, 2].barh(vp5.index[::-1], vp5['Average Rating'].values[::-1],
                color=plt.cm.coolwarm(np.linspace(0.3, 0.7, 5)))
axes[1, 2].set_title('Top 5 Vendors')
axes[1, 2].set_xlabel('Avg Rating')
axes[1, 2].set_xlim(0, 5.5)

plt.tight_layout()
plt.savefig('17_summary_dashboard.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 17_summary_dashboard.png")


# ================================================================
# TASK 16 - Linear Regression (Price -> Orders_Per_Day)
# ================================================================
separator("TASK 16 | LINEAR REGRESSION -- Price predicts Orders/Day")

X_reg = df[['Price']].values
y_reg = df['Orders_Per_Day'].values

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train_r, y_train_r)
y_pred_r = lr.predict(X_test_r)

mse  = mean_squared_error(y_test_r, y_pred_r)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test_r, y_pred_r)
r2   = r2_score(y_test_r, y_pred_r)

print("\n  Coefficient (slope) : %.4f" % lr.coef_[0])
print("  Intercept           : %.4f" % lr.intercept_)
print("  MAE                 : %.2f" % mae)
print("  RMSE                : %.2f" % rmse)
print("  R^2 Score           : %.4f" % r2)

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(X_test_r, y_test_r, color='#3498DB', alpha=0.6,
           label='Actual', edgecolors='navy', s=50)
x_line = np.linspace(X_test_r.min(), X_test_r.max(), 100).reshape(-1, 1)
ax.plot(x_line, lr.predict(x_line), color='red', linewidth=2, label='Regression Line')
ax.set_xlabel('Price (Rs.)')
ax.set_ylabel('Orders Per Day')
ax.set_title('Linear Regression: Price vs Orders Per Day', fontweight='bold')
ax.legend()
ax.text(0.05, 0.85, 'R^2 = %.4f\nRMSE = %.2f' % (r2, rmse),
        transform=ax.transAxes, fontsize=12,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
plt.tight_layout()
plt.savefig('18_linear_regression.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 18_linear_regression.png")


# ================================================================
# TASK 17 - Classification (Random Forest -> High Rated?)
# ================================================================
separator("TASK 17 | CLASSIFICATION -- Predict High Rating (>=4)")

le_food   = LabelEncoder()
le_loc    = LabelEncoder()
le_vendor = LabelEncoder()

df['Food_Enc']   = le_food.fit_transform(df['Food_Item'])
df['Loc_Enc']    = le_loc.fit_transform(df['Location'])
df['Vendor_Enc'] = le_vendor.fit_transform(df['Vendor_Name'])

features = ['Price', 'Orders_Per_Day', 'Food_Enc', 'Loc_Enc', 'Vendor_Enc']
X_clf = df[features].values
y_clf = df['High_Rated'].values

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_c, y_train_c)
y_pred_c = rf.predict(X_test_c)

acc = accuracy_score(y_test_c, y_pred_c)
print("\n  Accuracy : %.2f%%" % (acc * 100))
print("\n  Classification Report:")
print(classification_report(y_test_c, y_pred_c,
      target_names=['Low Rating (1-3)', 'High Rating (4-5)']))

# Confusion Matrix + Feature Importance
cm = confusion_matrix(y_test_c, y_pred_c)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low (1-3)', 'High (4-5)'],
            yticklabels=['Low (1-3)', 'High (4-5)'], ax=axes[0])
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')
axes[0].set_title('Confusion Matrix\nAccuracy: %.1f%%' % (acc * 100), fontweight='bold')

importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True)
axes[1].barh(importances.index, importances.values,
             color=plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(importances))))
axes[1].set_xlabel('Importance Score')
axes[1].set_title('Feature Importance (Random Forest)', fontweight='bold')

plt.suptitle('Classification: Predicting High-Rated Food Items',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('19_classification_rf.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 19_classification_rf.png")


# ================================================================
# TASK 18 - Correlation Heatmap
# ================================================================
separator("TASK 18 | CORRELATION HEATMAP")

corr_cols = ['Price', 'Rating', 'Orders_Per_Day', 'Value_Score', 'Revenue_Est',
             'Food_Enc', 'Loc_Enc', 'Vendor_Enc']
corr_matrix = df[corr_cols].corr().round(2)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, ax=ax,
            annot_kws={"size": 10})
ax.set_title('Correlation Heatmap -- All Numerical Features',
             fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig('20_correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("[OK] Saved: 20_correlation_heatmap.png")
print(corr_matrix.to_string())


# ================================================================
# FINAL SUMMARY
# ================================================================
separator("FINAL PROJECT SUMMARY")

print("""
  Dataset        : %d street food transactions
  Unique Items   : %d
  Unique Vendors : %d
  Locations      : %d

  Overall Avg Rating   : %.2f
  Average Price        : Rs.%.2f

  Most Popular Item    : %s (%d orders)
  Highest Rated Item   : %s (%.2f stars)
  Best Value Item      : %s (Score: %.3f)
  Top Location         : %s (%d orders)

  Regression  R^2      : %.4f
  Classifier Accuracy  : %.2f%%
""" % (
    len(df), df['Food_Item'].nunique(), df['Vendor_Name'].nunique(),
    df['Location'].nunique(),
    df['Rating'].mean(), df['Price'].mean(),
    food_popularity.idxmax(), food_popularity.max(),
    avg_rating_food.idxmax(), avg_rating_food.max(),
    value_df['Value_Score'].idxmax(), value_df['Value_Score'].max(),
    location_pop.idxmax(), location_pop.max(),
    r2, acc * 100
))

print("=" * 65)
print("  ALL 18 TASKS COMPLETED SUCCESSFULLY!")
print("=" * 65)
print("""
  Charts Saved:
   7_food_popularity_pie.png      -- Food popularity (pie chart)
   8_rating_histogram.png         -- Customer rating distribution
   9_top5_popular.png             -- Top 5 popular food items
  10_avg_rating_food.png          -- Avg rating by food item (Top 30)
  11_avg_rating_vendor.png        -- Avg rating by vendor
  12_popularity_vs_rating.png     -- Popularity vs rating scatter
  13_price_distribution.png       -- Price distribution
  14_most_expensive.png           -- Most expensive items (Top 20)
  15_best_value.png               -- Best value for money (Top 20)
  16_location_popularity.png      -- Location-wise analysis
  17_summary_dashboard.png        -- 6-panel summary dashboard
  18_linear_regression.png        -- Linear regression results
  19_classification_rf.png        -- Random forest classification
  20_correlation_heatmap.png      -- Correlation heatmap
""")
