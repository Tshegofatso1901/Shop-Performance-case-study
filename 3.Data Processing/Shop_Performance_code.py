# Databricks notebook source
# MAGIC %md
# MAGIC # How Is the Shop Performing? (Jan 2024 - Jun 2026)
# MAGIC Part 2: rebuild the clean table, then answer the business questions with charts and recommendations.
# MAGIC
# MAGIC Cleaning decisions used (same as the EDA notebook):
# MAGIC - Customers: missing Age -> median, missing City -> "Unknown", city spellings fixed
# MAGIC - Orders: Quantity 0 or negative removed, missing Quantity -> mode (1), missing Discount -> 0, 120 duplicates removed
# MAGIC - Unknown customer 999999 -> kept, labelled "No customer record"
# MAGIC - Revenue counts only orders that are Completed AND Paid

# COMMAND ----------

# MAGIC %md
# MAGIC 0. Import Libraries

# COMMAND ----------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

##Colours used in every chart
NAVY = "#0B1F44"
ORANGE = "#F08A24"
GREY = "#9AA3B2"

##Chart style helper: one message, a clear title, labelled axes, no clutter
def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=NAVY)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Data Ingestion: load the four tables into pandas

# COMMAND ----------

customer = spark.table("shop_performance.default.customers").toPandas()
orders = spark.table("shop_performance.default.orders").toPandas()
payments = spark.table("shop_performance.default.payments").toPandas()
products = spark.table("shop_performance.default.products").toPandas()

##Rows and columns of each table
for name, df in [("customers", customer), ("orders", orders), ("payments", payments), ("products", products)]:
    print(name, df.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC 2. Clean the Customers table

# COMMAND ----------

##Missing age -> median, missing city -> "Unknown"
customer["Age"] = customer["Age"].fillna(customer["Age"].median().round(0))
customer["City"] = customer["City"].fillna("Unknown")

##SignupDate from object to datetime
customer["SignupDate"] = pd.to_datetime(customer["SignupDate"], errors="coerce")

##One spelling per city: tehran -> Tehran, Mashad -> Mashhad
customer["City"] = customer["City"].str.strip().str.title()
customer["City"] = customer["City"].replace({"None": "Unknown", "Mashad": "Mashhad"})

##Checks
display(customer["City"].value_counts(dropna=False))
display(customer.isnull().sum())
display(customer.duplicated().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC 3. Clean the Orders table

# COMMAND ----------

##Remove rows where Quantity is 0 or negative (blank quantities are kept for now)
orders = orders[~(orders["Quantity"] <= 0)]

##Missing quantity -> the most common quantity (mode = 1), then whole numbers
orders["Quantity"] = orders["Quantity"].fillna(orders["Quantity"].mode()[0]).astype(int)

##OrderDate from object to datetime
orders["OrderDate"] = pd.to_datetime(orders["OrderDate"], errors="coerce")

##Duplicates: count, drop, check (must end at 0)
display(orders.duplicated().sum())
orders = orders.drop_duplicates().reset_index(drop=True)
display(orders.duplicated().sum())

##Missing discount -> 0 (no discount recorded)
orders["Discount"] = orders["Discount"].fillna(0)

##Missing payment method -> "Unknown"
orders["PaymentMethod"] = orders["PaymentMethod"].fillna("Unknown")

##Final checks
display(orders.shape)
display(orders.isnull().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC 4. Clean the Payments table

# COMMAND ----------

payments["PaymentDate"] = pd.to_datetime(payments["PaymentDate"], errors="coerce")
display(payments.isnull().sum())
display(payments["OrderID"].duplicated().sum())   # one payment per order, expect 0

# COMMAND ----------

# MAGIC %md
# MAGIC 5. Combine the tables (the row count must stay the same after every join)

# COMMAND ----------

n = len(orders)

merged = orders.merge(customer, on="CustomerID", how="left")
assert len(merged) == n

##Orders placed under the placeholder customer 999999 have no customer record
guest = merged["CustomerID"] == 999999
merged.loc[guest, "City"] = "No customer record"
merged.loc[guest, "CustomerSegment"] = "No customer record"

merged = merged.merge(products, on="ProductID", how="left")
assert len(merged) == n

merged = merged.merge(payments, on="OrderID", how="left")
assert len(merged) == n

display(merged.shape)
display(merged["PaymentStatus"].isnull().sum())   # orders with no payment record, expect 0

# COMMAND ----------

# MAGIC %md
# MAGIC 6. Create the new columns

# COMMAND ----------

##Revenue for each order line = Quantity x UnitPrice x (1 - Discount)
merged["Revenue"] = (merged["Quantity"] * merged["UnitPrice"] * (1 - merged["Discount"])).round(2)

##Year, Month and YearMonth from OrderDate (blank dates stay blank)
merged["Year"] = merged["OrderDate"].dt.year
merged["Month"] = merged["OrderDate"].dt.month
merged["YearMonth"] = merged["OrderDate"].dt.to_period("M").astype(str)

##Only Completed and Paid orders count as revenue
merged["ValidOrder"] = ((merged["Status"] == "Completed") & (merged["PaymentStatus"] == "Paid")).astype(int)
merged["ValidRevenue"] = merged["Revenue"] * merged["ValidOrder"]

valid_sales = merged[merged["ValidOrder"] == 1]

##Checks against the EDA notebook
display(merged.shape)
display(round(valid_sales["Revenue"].sum(), 2))
display(valid_sales["OrderID"].nunique())

# COMMAND ----------

# MAGIC %md
# MAGIC # Business Question 1: Headline numbers (KPI cards)

# COMMAND ----------

total_revenue = valid_sales["Revenue"].sum()
total_orders = valid_sales["OrderID"].nunique()
avg_order_value = total_revenue / total_orders

##Three big numbers, one per card
fig, axes = plt.subplots(1, 3, figsize=(12, 2.6))
cards = [("Total revenue", f"{total_revenue:,.0f}"),
         ("Orders", f"{total_orders:,.0f}"),
         ("Average order value", f"{avg_order_value:,.2f}")]
for ax, (label, value) in zip(axes, cards):
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=NAVY))
    ax.text(0.5, 0.58, value, ha="center", va="center", fontsize=28, fontweight="bold", color="white", transform=ax.transAxes)
    ax.text(0.5, 0.22, label, ha="center", va="center", fontsize=13, color=ORANGE, transform=ax.transAxes)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC # Business Question 2: Is revenue growing, shrinking or flat? Any seasonal peaks?

# COMMAND ----------

##Revenue per month (orders with no date are left out)
v = valid_sales[valid_sales["YearMonth"] != "NaT"]
monthly = v.groupby("YearMonth")["Revenue"].sum().round(2)
monthly_orders = v.groupby("YearMonth")["OrderID"].nunique()
display(monthly.reset_index())

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(monthly.index, monthly.values, color=NAVY, lw=2, marker="o", ms=4)
ax.set_xticks(range(0, len(monthly), 3))
ax.set_xticklabels(monthly.index[::3], rotation=45, ha="right")
ax.set_ylim(0)
style(ax, "Monthly revenue was flat until January 2026, then dropped", "", "Revenue")
plt.tight_layout()
plt.show()

# COMMAND ----------

##Seasonality: average revenue per calendar month, full years only (2024 and 2025)
season = (v[v["Year"].isin([2024, 2025])].groupby(["Year", "Month"])["Revenue"].sum()
          .groupby("Month").mean().round(0))
display(season.reset_index())

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(season.index, season.values, color=ORANGE)
ax.set_xticks(range(1, 13))
ax.set_ylim(0)
style(ax, "No strong seasonal peak: February is the only clear dip", "Month", "Average revenue")
plt.tight_layout()
plt.show()

# COMMAND ----------

##What caused the drop? Look at ALL orders (any status) and the customers behind them
m = merged[merged["YearMonth"] != "NaT"]
check = pd.DataFrame({
    "all_orders": m.groupby("YearMonth")["OrderID"].nunique(),
    "active_customers": m.groupby("YearMonth")["CustomerID"].nunique(),
    "valid_orders": monthly_orders,
    "avg_order_value": (monthly / monthly_orders).round(2),
    "share_valid": (monthly_orders / m.groupby("YearMonth")["OrderID"].nunique()).round(3)})
display(check.tail(12))

fig, ax = plt.subplots(figsize=(12, 4))
c = check.tail(18)
ax.bar(c.index, c["active_customers"], color=NAVY)
ax.set_xticklabels(c.index, rotation=45, ha="right")
style(ax, "The drop comes from fewer customers ordering, not smaller orders", "", "Customers who ordered")
plt.tight_layout()
plt.show()

##Order value and the share of valid orders stayed about the same. Fewer customers placed orders from February 2026.

# COMMAND ----------

# MAGIC %md
# MAGIC # Business Question 3: Products and categories

# COMMAND ----------

product_revenue = valid_sales.groupby("ProductName")["Revenue"].sum().sort_values()
product_units = valid_sales.groupby("ProductName")["Quantity"].sum().sort_values()
category_revenue = valid_sales.groupby("Category")["Revenue"].sum().sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].barh(product_revenue.index, product_revenue.values, color=NAVY)
style(axes[0], "Revenue: Headphones, Office Chair and Tablet lead", "Revenue")
axes[1].barh(product_units.index, product_units.values, color=ORANGE)
style(axes[1], "Units: Notebook, Phone Case and USB-C Cable lead", "Units sold")
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.barh(category_revenue.index, category_revenue.values, color=NAVY)
style(ax, "Electronics brings in half of all revenue", "Revenue")
plt.tight_layout()
plt.show()

display((category_revenue / category_revenue.sum() * 100).round(1).sort_values(ascending=False))

##The best sellers by revenue are not the best sellers by units. Cheap items sell most, expensive items earn most.

# COMMAND ----------

# MAGIC %md
# MAGIC # Business Question 4: Cities and customer segments

# COMMAND ----------

city_revenue = valid_sales.groupby("City")["Revenue"].sum().sort_values()
city_aov = (valid_sales.groupby("City")["Revenue"].sum() / valid_sales.groupby("City")["OrderID"].nunique()).round(2)
segment = valid_sales.groupby("CustomerSegment").agg(
    Revenue=("Revenue", "sum"), Orders=("OrderID", "nunique"), Buyers=("CustomerID", "nunique"))
segment["Avg_order_value"] = (segment["Revenue"] / segment["Orders"]).round(2)
segment["Revenue_per_buyer"] = (segment["Revenue"] / segment["Buyers"]).round(2)
display(segment)
display(city_aov.sort_values(ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
axes[0].barh(city_revenue.index, city_revenue.values, color=NAVY)
style(axes[0], "Tehran gives more than a quarter of revenue", "Revenue")
seg = segment.drop(index="No customer record", errors="ignore")
axes[1].bar(seg.index, seg["Revenue_per_buyer"], color=[NAVY, ORANGE, GREY])
axes[1].set_ylim(0)
style(axes[1], "A VIP buyer is worth no more\nthan a New one", "", "Revenue per buying customer")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC # Business Question 5: Cancelled, returned and failed

# COMMAND ----------

status_pct = (merged["Status"].value_counts(normalize=True) * 100).round(1)
payment_pct = (merged["PaymentStatus"].value_counts(normalize=True) * 100).round(1)
display(status_pct)
display(payment_pct)

##Failure rate by payment method
failure_rate = (merged.assign(failed=merged["PaymentStatus"] == "Failed")
                .groupby("PaymentMethod")["failed"].mean().mul(100).round(1).sort_values(ascending=False))
display(failure_rate)

##Money that did not become revenue
lost = pd.Series({
    "Cancelled": merged.loc[merged["Status"] == "Cancelled", "Revenue"].sum(),
    "Returned": merged.loc[merged["Status"] == "Returned", "Revenue"].sum(),
    "Completed but payment failed": merged.loc[(merged["Status"] == "Completed") & (merged["PaymentStatus"] == "Failed"), "Revenue"].sum(),
    "Completed but refunded": merged.loc[(merged["Status"] == "Completed") & (merged["PaymentStatus"] == "Refunded"), "Revenue"].sum()}).round(0)
display(lost)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fr = failure_rate.drop(index="Unknown", errors="ignore")
axes[0].bar(fr.index, fr.values, color=ORANGE)
axes[0].set_ylim(0, 6)
for i, val in enumerate(fr.values):
    axes[0].text(i, val + 0.1, f"{val}%", ha="center")
style(axes[0], "Every payment method fails at a similar rate", "", "% of payments failed")
axes[1].barh(lost.index[::-1], lost.values[::-1], color=NAVY)
style(axes[1], "Value that did not become revenue", "Order value")
plt.tight_layout()
plt.show()

##Some Cancelled and Returned orders show a Paid payment. These contradictions are excluded from revenue and should be checked with the finance team.

# COMMAND ----------

# MAGIC %md
# MAGIC # Business Question 6: Do bigger discounts lead to bigger orders?

# COMMAND ----------

disc = valid_sales.groupby("Discount").agg(
    Orders=("OrderID", "nunique"), Avg_units=("Quantity", "mean"),
    Avg_order_value=("Revenue", "mean"), Total_revenue=("Revenue", "sum")).round(2)
display(disc)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
labels = [f"{int(d * 100)}%" for d in disc.index]
axes[0].bar(labels, disc["Avg_units"], color=NAVY)
axes[0].set_ylim(0, 2.5)
style(axes[0], "Units per order stay flat...", "Discount", "Average units per order")
axes[1].bar(labels, disc["Avg_order_value"], color=ORANGE)
style(axes[1], "...so order value just falls", "Discount", "Average order value")
plt.tight_layout()
plt.show()

##Discounts do not make customers buy more. They only lower the revenue on each order.

# COMMAND ----------

# MAGIC %md
# MAGIC # Recommendations (backed by the numbers above)

# COMMAND ----------

##Numbers used in the recommendations, calculated here so they can be traced
disc_given = (merged.loc[merged["ValidOrder"] == 1, "Quantity"] * merged.loc[merged["ValidOrder"] == 1, "UnitPrice"]
              - merged.loc[merged["ValidOrder"] == 1, "Revenue"]).sum()
before = v[v["YearMonth"] <= "2026-01"].groupby("YearMonth")["Revenue"].sum().tail(12).mean()
after = v[v["YearMonth"] >= "2026-02"].groupby("YearMonth")["Revenue"].sum().mean()
completed_not_paid = merged[(merged["Status"] == "Completed") & (merged["PaymentStatus"] != "Paid")]["Revenue"].sum()

print(f"1. Revenue per month fell from about {before:,.0f} (last 12 months to Jan 2026) to about {after:,.0f} since Feb 2026: {(after / before - 1) * 100:.0f}%")
print(f"2. Discounts given away on valid orders: {disc_given:,.0f}, with no rise in units per order")
print(f"3. Completed orders with a failed or refunded payment: {completed_not_paid:,.0f} of order value not collected")

##Recommendation 1: Find out why fewer customers ordered from February 2026 (marketing, stock, website, competitors) and run a win-back campaign.
##Recommendation 2: Cut the 15-30% discounts. They lower revenue per order and do not increase units. Test 5-10% only.
##Recommendation 3: Recover failed and refunded payments (retry failed payments, remind customers) and check the Cancelled orders that show Paid.

# COMMAND ----------

# MAGIC %md
# MAGIC # Export the clean table (for Power BI / Tableau / Excel)

# COMMAND ----------

export = merged[["OrderID", "OrderDate", "YearMonth", "Year", "Month", "Status", "PaymentStatus",
                 "PaymentMethod", "City", "CustomerSegment", "ProductName", "Category",
                 "UnitPrice", "Quantity", "Discount", "Revenue", "ValidOrder", "ValidRevenue"]].copy()
export["OrderDate"] = export["OrderDate"].dt.strftime("%Y-%m-%d")

display(export.shape)
display(export["ValidRevenue"].sum())
display(export["ValidOrder"].sum())
display(export)
