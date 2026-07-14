import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set page layout to wide mode
st.set_page_config(
    page_title="Netflix Data Analysis Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme styling configuration
NETFLIX_RED = '#E50914'
DARK_BG = '#111111'
TEXT_COLOR = 'white'
GRID_COLOR = '#333333'

plt.rcParams.update({
    'text.color': TEXT_COLOR,
    'axes.labelcolor': TEXT_COLOR,
    'xtick.color': TEXT_COLOR,
    'ytick.color': TEXT_COLOR,
    'figure.facecolor': DARK_BG,
    'axes.facecolor': DARK_BG
})

# -----------------------------------------------------------------------------
# 1. DATA LOADING & 
@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")

    # Fill missing values
    df["country"] = df["country"].fillna("Unknown")
    df["listed_in"] = df["listed_in"].fillna("Unknown")
    df["date_added"] = df["date_added"].fillna("").str.strip()

    # Convert date_added to datetime
    df["date_added"] = pd.to_datetime(
        df["date_added"],
        format="mixed",
        errors="coerce"
    )

    # Create year_added
    df["year_added"] = df["date_added"].dt.year
    df["year_added"] = (
        df["year_added"]
        .fillna(df["release_year"])
        .astype(int)
    )

    return df

df = load_data()

# -----------------------------------------------------------------------------
# 2. SIDEBAR FILTER CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.markdown(f"<h2 style='color:{NETFLIX_RED};'>Dashboard Filters</h2>", unsafe_allow_html=True)

content_types = st.sidebar.multiselect(
    "Select Content Type",
    options=df['type'].unique(),
    default=df['type'].unique()
)

min_year = int(df['release_year'].min())
max_year = int(df['release_year'].max())
year_range = st.sidebar.slider(
    "Select Release Year Range",
    min_value=min_year,
    max_value=max_year,
    value=(2010, max_year)
)

# Apply filter masks to global dataset
filtered_df = df[
    (df['type'].isin(content_types)) &
    (df['release_year'].between(year_range[0], year_range[1]))
]

# -----------------------------------------------------------------------------
# 3. DASHBOARD MAIN VIEW HEADER & KPI METRICS
# -----------------------------------------------------------------------------
st.markdown(f"<h1 style='text-align: center; color: {NETFLIX_RED};'>🎬 Netflix Content Catalog Analysis</h1>", unsafe_allow_html=True)
st.markdown("---")

# Quick metric indicator layout cards
kpi1, kpi2, kpi3 = st.columns(3)
with kpi1:
    st.metric(label="Total Catalog Titles", value=len(filtered_df))
with kpi2:
    st.metric(label="Total Movies Available", value=len(filtered_df[filtered_df['type'] == 'Movie']))
with kpi3:
    st.metric(label="Total TV Shows Available", value=len(filtered_df[filtered_df['type'] == 'TV Show']))

st.markdown("---")

# -----------------------------------------------------------------------------
# 4. ROW 1 VISUALIZATIONS: TYPE RATIOS & ACCUMULATION HISTORY
# -----------------------------------------------------------------------------
row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.subheader("Content Type Split")
    if not filtered_df.empty:
        counts = filtered_df['type'].value_counts()
        
        fig, ax = plt.subplots(figsize=(6, 5))
        wedges, texts, autotexts = ax.pie(
            counts, 
            labels=counts.index, 
            autopct='%1.1f%%', 
            startangle=90, 
            colors=[NETFLIX_RED, '#333333'],
            wedgeprops={'edgecolor': DARK_BG, 'linewidth': 3, 'antialiased': True}
        )
        
        # Format text parameters inside the pie slices
        for text in texts:
            text.set_color(TEXT_COLOR)
        for autotext in autotexts:
            autotext.set_color(TEXT_COLOR)
            autotext.set_weight('bold')
            
        # Draw center spacer mask to form a donut chart
        centre_circle = plt.Circle((0,0), 0.70, fc=DARK_BG)
        ax.add_artist(centre_circle)
        ax.axis('equal')  
        
        st.pyplot(fig)
    else:
        st.info("No data available for the selected filters.")

with row1_col2:
    st.subheader("Content Additions Timeline")
    if not filtered_df.empty:
        timeline_df = filtered_df.groupby(['year_added', 'type']).size().unstack(fill_value=0).reset_index()
        
        fig, ax = plt.subplots(figsize=(7, 5))
        
        if 'Movie' in timeline_df.columns:
            sns.lineplot(data=timeline_df, x='year_added', y='Movie', marker='o', color=NETFLIX_RED, label='Movie', ax=ax, linewidth=2.5)
        if 'TV Show' in timeline_df.columns:
            sns.lineplot(data=timeline_df, x='year_added', y='TV Show', marker='o', color='#888888', label='TV Show', ax=ax, linewidth=2.5)
            
        ax.set_xlabel("Year Content Was Added")
        ax.set_ylabel("Production Unit Counts")
        ax.grid(True, color=GRID_COLOR, linestyle=':', alpha=0.6)
        ax.legend(facecolor=DARK_BG, edgecolor=GRID_COLOR)
        
        st.pyplot(fig)
    else:
        st.info("No data available for the selected filters.")

st.markdown("---")

# -----------------------------------------------------------------------------
# 5. ROW 2 VISUALIZATIONS: TEXT UNNESTING FOR GENRES & COUNTRIES
# -----------------------------------------------------------------------------
row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.subheader("Top 10 Genres Exploded")
    if not filtered_df.empty:
        # Split comma-separated lists and flatten array sequences
        exploded_genres = filtered_df['listed_in'].str.split(', ').explode()
        top_genres = exploded_genres.value_counts().head(10)
        
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(
            x=top_genres.values, 
            y=top_genres.index, 
            palette=sns.color_palette("Reds_r", n_colors=10),
            ax=ax
        )
        
        ax.set_xlabel("Volume of Titles Listed")
        ax.xaxis.grid(True, color=GRID_COLOR, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        
        st.pyplot(fig)
    else:
        st.info("No data available for the selected filters.")

with row2_col2:
    st.subheader("Top 10 Source Countries")
    if not filtered_df.empty:
        # Split comma-separated country entries and flatten
        exploded_countries = filtered_df['country'].str.split(', ').explode()
        top_countries = exploded_countries.value_counts().head(10)
        
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.barplot(
            x=top_countries.values, 
            y=top_countries.index, 
            palette=sns.color_palette("Greys_r", n_colors=10),
            ax=ax
        )
        
        ax.set_xlabel("Volume of Titles Associated")
        ax.xaxis.grid(True, color=GRID_COLOR, linestyle='--', alpha=0.5)
        ax.set_axisbelow(True)
        
        st.pyplot(fig)
    else:
        st.info("No data available for the selected filters.")

# -----------------------------------------------------------------------------
# 6. RAW INTERACTIVE DATA VIEW
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("Filtered Target Catalog Dataset Records")
st.dataframe(filtered_df[['show_id', 'type', 'title', 'country', 'release_year', 'listed_in']], use_container_width=True)