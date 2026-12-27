"""Example script demonstrating Venn and Euler diagrams for set overlap visualization."""

import pandas as pd

from openretailscience.plots import venn

# venn.plot reads one row per region: 0/1 flags group_1..group_n (group_i is labels[i - 1]) and a value
# column. CrossShop(...).df has this shape:
# venn.plot(cs.df, labels=cs.labels, value_col="members_share", subset_label_formatter=lambda v: f"{v:.0%}").

# Example 1: 3-set Venn diagram (fixed circles)
df_3set = pd.DataFrame(
    {
        "group_1": [1, 0, 0, 1, 1, 0, 1],
        "group_2": [0, 1, 0, 1, 0, 1, 1],
        "group_3": [0, 0, 1, 0, 1, 1, 1],
        "members_share": [0.119, 0.090, 0.239, 0.209, 0.134, 0.104, 0.105],
    },
)

venn.plot(
    df=df_3set,
    labels=["Electronics", "Clothing", "Home"],
    value_col="members_share",
    title="Customer Cross-Shopping Patterns",
    vary_size=False,
    subset_label_formatter=lambda v: f"{v:.1%}",
    source_text="Source: Transaction Data 2024",
)

# Example 2: 3-set Euler diagram (proportional sizing)
venn.plot(
    df=df_3set,
    labels=["Online Buyers", "Store Buyers", "App Users"],
    value_col="members_share",
    title="Customer Channel Usage Overlap",
    vary_size=True,  # Euler diagram with proportional circles
    subset_label_formatter=lambda v: f"{v * 100:.0f}%",
    source_text="Source: Multi-Channel Analysis",
)

# Example 3: 2-set diagram of customer counts with a custom formatter
df_segments = pd.DataFrame({"group_1": [1, 0, 1], "group_2": [0, 1, 1], "members": [450, 380, 170]})

venn.plot(
    df=df_segments,
    labels=["Email Subscribers", "SMS Subscribers"],
    value_col="members",
    title="Communication Channel Opt-Ins",
    vary_size=True,
    subset_label_formatter=lambda v: f"{int(v)} customers",
)
