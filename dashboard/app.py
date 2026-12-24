
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Spain Top 50 Analytics",
    page_icon="🎵",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "analysis_data"


# =========================================================
# 2. DATA LOADING AND VALIDATION
# =========================================================

@st.cache_data
def load_data():

    filenames = {
        "lifecycle": "song_lifecycle_summary.csv",
        "daily": "daily_entry_exit_summary.csv",
        "monthly": "playlist_churn_monthly.csv",
        "stages": "song_lifecycle_stages.csv",
        "explicit": "explicit_performance_summary.csv",
        "album": "album_single_performance_summary.csv",
        "duration": "duration_category_summary.csv",
        "album_size": "album_size_summary.csv",
        "popularity": "popularity_category_summary.csv",
        "peak": "peak_position_distribution.csv",
    }

    datasets = {}

    for key, filename in filenames.items():

        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {path}"
            )

        datasets[key] = pd.read_csv(path)

    date_columns = [
        "date",
        "entry_date",
        "last_seen_date",
        "peak_date",
        "first_appearance_date",
        "previous_observation_date"
    ]

    for df in datasets.values():

        for column in date_columns:

            if column in df.columns:
                df[column] = pd.to_datetime(
                    df[column],
                    errors="coerce"
                )

    # Convert Boolean columns safely
    boolean_columns = [
        "is_explicit",
        "is_explicit_conflict",
        "album_type_conflict",
        "duration_ms_conflict",
        "total_tracks_conflict",
        "metadata_conflict_any",
        "metadata_conflict"
    ]

    for df in datasets.values():

        for column in boolean_columns:

            if column in df.columns and df[column].dtype == "object":

                normalized = (
                    df[column]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )

                df[column] = normalized.map({
                    "true": True,
                    "1": True,
                    "yes": True,
                    "false": False,
                    "0": False,
                    "no": False
                }).fillna(False).astype(bool)

    required_columns = {
        "date",
        "track_key",
        "song",
        "artist",
        "position",
        "popularity",
        "lifecycle_stage",
        "is_explicit",
        "is_explicit_conflict",
        "album_type",
        "album_type_conflict"
    }

    missing = required_columns.difference(
        datasets["stages"].columns
    )

    if missing:
        raise ValueError(
            "Missing columns in lifecycle stages dataset: "
            + ", ".join(sorted(missing))
        )

    return datasets


try:

    data = load_data()

except Exception as error:

    st.error(f"Dataset loading error: {error}")
    st.stop()


# =========================================================
# 3. SIDEBAR FILTERS
# =========================================================

st.sidebar.title("Spain Top 50")
st.sidebar.caption("Interactive Music Analytics")

st.sidebar.divider()

st.sidebar.subheader("Global Filters")

stages_data = data["stages"].copy()

stages_data = stages_data.dropna(
    subset=["date"]
)

if stages_data.empty:

    st.error("No valid dates found in the dataset.")
    st.stop()

min_date = stages_data["date"].min().date()
max_date = stages_data["date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(selected_dates, (tuple, list)):

    if len(selected_dates) == 2:
        start_date, end_date = selected_dates

    elif len(selected_dates) == 1:
        start_date = end_date = selected_dates[0]

    else:
        start_date, end_date = min_date, max_date

else:

    start_date = end_date = selected_dates

if start_date > end_date:

    st.sidebar.error(
        "Start date must be on or before end date."
    )
    st.stop()


selected_stage = st.sidebar.selectbox(
    "Lifecycle Stage",
    [
        "All Stages",
        "New Entry",
        "Growth",
        "Peak",
        "Mature",
        "Decline"
    ]
)


selected_explicit = st.sidebar.selectbox(
    "Explicit Content",
    [
        "All Content",
        "Explicit",
        "Non-Explicit"
    ]
)


selected_album = st.sidebar.selectbox(
    "Release Type",
    [
        "All Release Types",
        "Album",
        "Single"
    ]
)


if st.sidebar.button("Reset All Filters"):
    st.rerun()


# =========================================================
# 4. APPLY FILTERS
# =========================================================

filtered_stages = stages_data[
    stages_data["date"].dt.date.between(
        start_date,
        end_date
    )
].copy()


if selected_stage != "All Stages":

    filtered_stages = filtered_stages[
        filtered_stages["lifecycle_stage"] == selected_stage
    ]


if selected_explicit != "All Content":

    filtered_stages = filtered_stages[
        filtered_stages["is_explicit_conflict"] == False
    ]

    explicit_value = selected_explicit == "Explicit"

    filtered_stages = filtered_stages[
        filtered_stages["is_explicit"] == explicit_value
    ]


if selected_album != "All Release Types":

    filtered_stages = filtered_stages[
        filtered_stages["album_type_conflict"] == False
    ]

    filtered_stages = filtered_stages[
        filtered_stages["album_type"].astype(str).str.lower()
        == selected_album.lower()
    ]


# Track-level summary

if filtered_stages.empty:

    filtered_lifecycle = pd.DataFrame(
        columns=[
            "track_key",
            "song",
            "artist",
            "observed_chart_days",
            "average_position",
            "peak_position",
            "average_popularity"
        ]
    )

else:

    filtered_lifecycle = (
        filtered_stages.groupby(
            ["track_key", "song", "artist"],
            as_index=False
        )
        .agg(
            observed_chart_days=("date", "nunique"),
            average_position=("position", "mean"),
            peak_position=("position", "min"),
            average_popularity=("popularity", "mean")
        )
    )


# Date-filtered playlist movement

daily = data["daily"].dropna(
    subset=["date"]
).copy()

daily = daily[
    daily["date"].dt.date.between(
        start_date,
        end_date
    )
].copy()


# =========================================================
# 5. DASHBOARD HEADER
# =========================================================

st.title("Spain Top 50 Analytics Dashboard")

st.markdown(
    """
    **Content Maturity, Release Lifecycle & Playlist Rotation Analysis**

    Explore song performance, playlist movement, lifecycle stages,
    content characteristics and release patterns.
    """
)

st.caption(
    f"Selected period: {start_date} to {end_date}"
)

st.divider()


# =========================================================
# 6. NAVIGATION
# =========================================================

page = st.sidebar.radio(
    "Dashboard Modules",
    [
        "Overview",
        "Song Lifecycle",
        "Entry vs Exit",
        "Lifecycle Stages",
        "Content Maturity",
        "Release Analysis",
        "Playlist Churn"
    ]
)


# =========================================================
# 7. OVERVIEW
# =========================================================

if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    average_days = (
        filtered_lifecycle["observed_chart_days"].mean()
        if not filtered_lifecycle.empty else 0
    )

    average_pop = (
        filtered_lifecycle["average_popularity"].mean()
        if not filtered_lifecycle.empty else 0
    )

    # Individual bordered containers improve KPI separation.
    with col1:
        with st.container(border=True):
            st.metric(
                "Tracks",
                f"{filtered_lifecycle['track_key'].nunique():,}"
            )

    with col2:
        with st.container(border=True):
            st.metric(
                "Chart Observations",
                f"{len(filtered_stages):,}"
            )

    with col3:
        with st.container(border=True):
            st.metric(
                "Average Observed Days",
                f"{average_days:.1f}"
            )

    with col4:
        with st.container(border=True):
            st.metric(
                "Average Popularity",
                f"{average_pop:.2f}"
            )

    st.caption(
        "Metrics reflect the selected date range and filters. "
        "Observed days count chart appearances within the selected period."
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Lifecycle Stage Distribution")

        if not filtered_stages.empty:

            stage_counts = (
                filtered_stages["lifecycle_stage"]
                .value_counts()
                .rename_axis("Lifecycle Stage")
                .reset_index(name="Observations")
            )

            total_observations = int(stage_counts["Observations"].sum())
            stage_counts["Share"] = (
                stage_counts["Observations"] / total_observations * 100
            )

            fig = px.pie(
                stage_counts,
                names="Lifecycle Stage",
                values="Observations",
                hole=0.58,
                color="Lifecycle Stage",
                color_discrete_map={
                    "New Entry": "#00CC96",
                    "Growth": "#636EFA",
                    "Peak": "#EF553B",
                    "Mature": "#AB63FA",
                    "Decline": "#FFA15A"
                }
            )

            fig.update_traces(
                textposition="inside",
                texttemplate="%{percent:.1%}",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Observations: %{value:,.0f}<br>"
                    "Share: %{percent:.1%}"
                    "<extra></extra>"
                )
            )

            fig.add_annotation(
                text=f"<b>{total_observations:,}</b><br>Observations",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=15)
            )

            fig.update_layout(
                legend_title_text="Lifecycle Stage",
                margin=dict(t=25, b=20, l=10, r=10)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "No data available for the selected filters."
            )

    with right:

        st.subheader("Popularity vs Chart Longevity")

        if not filtered_lifecycle.empty:

            correlation = filtered_lifecycle[
                ["average_popularity", "observed_chart_days"]
            ].corr().iloc[0, 1]

            fig = px.scatter(
                filtered_lifecycle,
                x="average_popularity",
                y="observed_chart_days",
                hover_name="song",
                hover_data={
                    "artist": True,
                    "peak_position": True,
                    "average_popularity": ":.2f",
                    "observed_chart_days": True
                },
                labels={
                    "average_popularity": "Average Popularity",
                    "observed_chart_days": "Observed Chart Days",
                    "peak_position": "Best Chart Position",
                    "artist": "Artist"
                },
                opacity=0.72
            )

            fig.update_traces(
                marker=dict(size=8, line=dict(width=0.5, color="#1f2937"))
            )

            fig.update_layout(
                title=f"Popularity vs Chart Longevity | Pearson r = {correlation:.3f}",
                margin=dict(t=55, b=35, l=15, r=15),
                hoverlabel=dict(namelength=-1)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Pearson correlation measures linear association. "
                "It does not establish that popularity causes longer chart presence."
            )

        else:

            st.info(
                "No data available for the selected filters."
            )

    st.subheader("Top 10 Tracks by Chart Presence")

    if not filtered_lifecycle.empty:

        top_tracks = filtered_lifecycle.nlargest(
            10,
            "observed_chart_days"
        )

        top_tracks = top_tracks.sort_values("observed_chart_days")

        fig = px.bar(
            top_tracks,
            x="observed_chart_days",
            y="song",
            orientation="h",
            text="observed_chart_days",
            hover_data={
                "artist": True,
                "peak_position": True,
                "observed_chart_days": True
            },
            labels={
                "observed_chart_days": "Observed Chart Appearances (Days)",
                "song": "Track",
                "artist": "Artist",
                "peak_position": "Best Chart Position"
            }
        )

        fig.update_traces(
            texttemplate="%{x:.0f}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Artist: %{customdata[0]}<br>"
                "Observed chart appearances: %{x:.0f}<br>"
                "Best chart position: %{customdata[1]}"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            title="Top 10 Tracks by Observed Chart Appearances",
            xaxis_title="Observed Chart Appearances (Days)",
            yaxis_title="Track",
            margin=dict(t=55, b=35, l=15, r=45),
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Counts represent the number of available chart snapshots in which "
            "each track appeared within the selected date range."
        )

# =========================================================
# 8. SONG LIFECYCLE
# =========================================================

elif page == "Song Lifecycle":

    st.header("Song Lifecycle Timeline")

    if filtered_stages.empty:

        st.warning(
            "No tracks match the selected filters."
        )

    else:

        timeline_data = filtered_stages.copy()

        # Prepare track selection options
        track_options = (
            timeline_data[
                ["track_key", "song", "artist"]
            ]
            .dropna(subset=["track_key"])
            .drop_duplicates(subset=["track_key"])
            .sort_values(["song", "artist"])
            .reset_index(drop=True)
        )

        # Create readable track labels
        track_labels = {
            row["track_key"]: (
                f'{row["song"]} - {row["artist"]}'
            )
            for _, row in track_options.iterrows()
        }

        available_tracks = (
            track_options["track_key"].tolist()
        )

        # Default selection: five tracks
        default_tracks = available_tracks[:5]

        selected_tracks = st.multiselect(
            "Select tracks for timeline (recommended: up to 5)",
            options=available_tracks,
            default=default_tracks,
            format_func=lambda track_key: track_labels.get(
                track_key,
                str(track_key)
            )
        )

        # Filter selected tracks
        selected_timeline = timeline_data[
            timeline_data["track_key"].isin(selected_tracks)
        ].copy()

        if not selected_timeline.empty:

            # Create readable track labels
            selected_timeline["track_label"] = (
                selected_timeline["song"].astype(str)
                + " - "
                + selected_timeline["artist"].astype(str)
            )

            # Interactive timeline using observation markers
            fig = px.scatter(
                selected_timeline.sort_values("date"),
                x="date",
                y="position",
                color="track_label",
                hover_name="song",
                hover_data={
                    "artist": True,
                    "date": True,
                    "position": True,
                    "popularity": True,
                    "lifecycle_stage": True,
                    "track_label": False
                },
                labels={
                    "date": "Snapshot Date",
                    "position": "Spain Top 50 Position",
                    "track_label": "Track",
                    "artist": "Artist",
                    "popularity": "Popularity",
                    "lifecycle_stage": "Lifecycle Stage"
                }
            )

            fig.update_traces(
                marker=dict(
                    size=9,
                    opacity=0.82
                )
            )

            # Position 1 at the top, position 50 at the bottom
            fig.update_yaxes(
                range=[50.5, 0.5],
                dtick=5,
                title="Chart Position (1 = Highest)"
            )

            fig.update_xaxes(
                title="Date",
                showgrid=True
            )

            fig.update_layout(
                height=620,
                legend_title_text="Track",
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.2,
                    xanchor="left",
                    x=0
                ),
                hovermode="closest",
                margin=dict(
                    t=35,
                    b=120,
                    l=25,
                    r=25
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Each marker represents an observed chart snapshot. "
                "Gaps between markers are not treated as continuous chart presence."
            )

        else:

            st.info(
                "Select at least one track to display its timeline."
            )

        # Track performance summary
        st.subheader("Track Performance Summary")

        if not filtered_lifecycle.empty:

            st.dataframe(
                filtered_lifecycle.sort_values(
                    "observed_chart_days",
                    ascending=False
                ).round(2),
                use_container_width=True,
                hide_index=True
            )


elif page == "Entry vs Exit":
    st.header("Playlist Entry and Exit Analysis")

    if daily.empty:
        st.warning("No playlist movement data for this date range.")

    else:
        # KPI Cards
        col1, col2, col3 = st.columns(3)

        with col1:
            with st.container(border=True):
                st.metric(
                    "Total Entries",
                    f"{int(daily['new_entries'].sum()):,}"
                )

        with col2:
            with st.container(border=True):
                st.metric(
                    "Total Exits",
                    f"{int(daily['exits'].sum()):,}"
                )

        with col3:
            with st.container(border=True):
                st.metric(
                    "Average Retained Tracks",
                    f"{daily['retained_tracks'].mean():.2f}"
                )

        st.divider()

        # Entries vs Exits Chart
        st.subheader("Playlist Movement Over Time")

        chart_data = daily.sort_values("date").copy()

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=chart_data["date"],
                y=chart_data["new_entries"],
                mode="lines+markers",
                name="New Entries",
                line=dict(width=2),
                marker=dict(size=7),
                hovertemplate=(
                    "<b>New Entries</b><br>"
                    "Date: %{x|%d %b %Y}<br>"
                    "Tracks: %{y}<extra></extra>"
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=chart_data["date"],
                y=chart_data["exits"],
                mode="lines+markers",
                name="Exits",
                line=dict(width=2),
                marker=dict(size=7),
                hovertemplate=(
                    "<b>Exits</b><br>"
                    "Date: %{x|%d %b %Y}<br>"
                    "Tracks: %{y}<extra></extra>"
                )
            )
        )

        fig.update_layout(
            title="New Entries vs Exits Between Available Snapshots",
            xaxis_title="Snapshot Date",
            yaxis_title="Number of Tracks",
            hovermode="x unified",
            height=480,
            legend_title="Playlist Movement",
            margin=dict(t=60, b=40, l=30, r=30)
        )

        fig.update_yaxes(dtick=1)

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Each comparison is between consecutive available snapshots. "
            "Some snapshots may be separated by more than one calendar day."
        )

        # Daily Movement Table
        st.divider()
        st.subheader("Snapshot-to-Snapshot Movement Details")

        display_columns = [
            "date",
            "previous_snapshot_date",
            "new_entries",
            "exits",
            "retained_tracks",
            "entry_rate",
            "exit_rate",
            "turnover_rate"
        ]

        available_columns = [
            col for col in display_columns if col in chart_data.columns
        ]

        movement_table = (
            chart_data[available_columns]
            .sort_values("date", ascending=False)
            .reset_index(drop=True)
        )

        st.dataframe(
            movement_table,
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 10. LIFECYCLE STAGES
# =========================================================

elif page == "Lifecycle Stages":
    st.header("Song Lifecycle Stage Analysis")

    if filtered_stages.empty:
        st.warning("No data available for the selected filters.")

    else:
        st.subheader("Lifecycle Stage Distribution")

        stage_counts = (
            filtered_stages["lifecycle_stage"]
            .value_counts()
            .rename_axis("Lifecycle Stage")
            .reset_index(name="Observations")
        )

        total_observations = stage_counts["Observations"].sum()

        stage_counts["Percentage"] = (
            stage_counts["Observations"] / total_observations * 100
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Observations", f"{total_observations:,}")

        with col2:
            st.metric(
                "Lifecycle Stages",
                stage_counts["Lifecycle Stage"].nunique()
            )

        fig = px.pie(
            stage_counts,
            names="Lifecycle Stage",
            values="Observations",
            hole=0.55,
            title="Distribution of Chart Observations Across Lifecycle Stages",
            hover_data=["Percentage"]
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent",
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Observations: %{value:,}<br>"
                "Share: %{percent:.1%}<extra></extra>"
            )
        )

        fig.update_layout(
            height=500,
            annotations=[
                dict(
                    text=f"{total_observations:,}<br>Observations",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font_size=17
                )
            ]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("Lifecycle Stage Summary")

        st.dataframe(
            stage_counts.sort_values(
                "Observations", ascending=False
            ).round(2),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Snapshot-Level Lifecycle Records")

        detail_columns = [
            "date",
            "song",
            "artist",
            "position",
            "popularity",
            "lifecycle_stage"
        ]

        available_columns = [
            col for col in detail_columns
            if col in filtered_stages.columns
        ]

        st.dataframe(
            filtered_stages[available_columns].sort_values(
                "date", ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Lifecycle stages are project-defined analytical categories, "
            "not official Spotify classifications. Stage observations "
            "represent chart snapshots, not necessarily continuous presence."
        )



# =========================================================
# 11. CONTENT MATURITY
# =========================================================


elif page == "Content Maturity":
    st.header("Content Maturity Analysis")

    explicit = data["explicit"].copy()

    if explicit.empty:
        st.warning("Content maturity data is unavailable.")

    else:
        st.subheader("Explicit vs Non-Explicit Tracks")

        content_data = explicit.copy()

        content_data = content_data.sort_values(
            "content_category"
        )

        # KPI Cards
        col1, col2 = st.columns(2)

        with col1:
            with st.container(border=True):
                st.metric(
                    "Total Consistent Tracks",
                    f"{int(content_data['unique_tracks'].sum()):,}"
                )

        with col2:
            with st.container(border=True):
                st.metric(
                    "Content Categories",
                    content_data["content_category"].nunique()
                )

        st.divider()

        # Chart 1: Average Chart Longevity
        st.subheader("Average Chart Longevity")

        fig1 = px.bar(
            content_data,
            x="content_category",
            y="average_chart_days",
            text="average_chart_days",
            color="content_category",
            hover_data=[
                "unique_tracks",
                "median_chart_days",
                "average_calendar_span"
            ],
            labels={
                "content_category": "Content Category",
                "average_chart_days": "Average Chart Days",
                "unique_tracks": "Unique Tracks",
                "median_chart_days": "Median Chart Days",
                "average_calendar_span": "Average Calendar Span"
            },
            title="Average Observed Chart Days by Content Category"
        )

        fig1.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        fig1.update_layout(
            height=430,
            showlegend=False,
            yaxis_title="Average Observed Chart Days",
            xaxis_title="Content Category"
        )

        st.plotly_chart(fig1, use_container_width=True)

        st.divider()

        # Chart 2: Average Popularity
        st.subheader("Average Popularity Comparison")

        fig2 = px.bar(
            content_data,
            x="content_category",
            y="average_popularity",
            text="average_popularity",
            color="content_category",
            hover_data=[
                "unique_tracks",
                "average_chart_days",
                "average_peak_position"
            ],
            labels={
                "content_category": "Content Category",
                "average_popularity": "Average Popularity",
                "unique_tracks": "Unique Tracks",
                "average_chart_days": "Average Chart Days",
                "average_peak_position": "Average Peak Position"
            },
            title="Average Popularity by Content Category"
        )

        fig2.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        fig2.update_layout(
            height=430,
            showlegend=False,
            yaxis_title="Average Popularity",
            xaxis_title="Content Category"
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # Detailed Comparison Table
        st.subheader("Content Category Comparison")

        display_columns = [
            "content_category",
            "unique_tracks",
            "average_chart_days",
            "median_chart_days",
            "average_calendar_span",
            "average_peak_position",
            "average_popularity"
        ]

        available_columns = [
            col for col in display_columns
            if col in content_data.columns
        ]

        st.dataframe(
            content_data[available_columns].round(2),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Five tracks with conflicting explicit-content metadata "
            "were excluded from this comparison. Chart longevity "
            "represents observed appearances, not continuous tenure. "
            "Popularity is not a direct measure of streams."
        )


# =========================================================
# 12. RELEASE ANALYSIS
# =========================================================

elif page == "Release Analysis":

    st.header("Release Characteristics")

    release_data = filtered_stages[
        filtered_stages["album_type_conflict"] == False
    ].copy()

    if release_data.empty:

        st.warning("No consistent release metadata is available.")

    else:

        # -----------------------------------------
        # 1. ALBUM VS SINGLE ANALYSIS
        # -----------------------------------------

        st.subheader("Album vs Single Comparison")

        release_track_summary = (
            release_data.groupby(
                ["track_key", "song", "artist", "album_type"],
                as_index=False
            )
            .agg(
                observed_chart_days=("date", "nunique"),
                average_popularity=("popularity", "mean"),
                average_position=("position", "mean")
            )
        )

        release_summary = (
            release_track_summary.groupby("album_type")
            .agg(
                unique_tracks=("track_key", "nunique"),
                average_chart_days=("observed_chart_days", "mean"),
                median_chart_days=("observed_chart_days", "median"),
                average_popularity=("average_popularity", "mean"),
                average_position=("average_position", "mean")
            )
            .reset_index()
        )

        col1, col2 = st.columns(2)

        with col1:
            with st.container(border=True):
                st.metric(
                    "Consistent Tracks",
                    f"{release_track_summary['track_key'].nunique():,}"
                )

        with col2:
            with st.container(border=True):
                st.metric(
                    "Release Categories",
                    release_summary["album_type"].nunique()
                )

        left, right = st.columns(2)

        with left:

            fig1 = px.bar(
                release_summary,
                x="album_type",
                y="unique_tracks",
                color="album_type",
                text="unique_tracks",
                title="Unique Tracks by Release Type",
                labels={
                    "album_type": "Release Type",
                    "unique_tracks": "Unique Tracks"
                }
            )

            fig1.update_traces(textposition="outside")
            fig1.update_layout(showlegend=False, height=420)

            st.plotly_chart(fig1, use_container_width=True)

        with right:

            fig2 = px.bar(
                release_summary,
                x="album_type",
                y="average_chart_days",
                color="album_type",
                text="average_chart_days",
                title="Average Observed Chart Days",
                labels={
                    "album_type": "Release Type",
                    "average_chart_days": "Average Chart Days"
                }
            )

            fig2.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside"
            )

            fig2.update_layout(showlegend=False, height=420)

            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Release Type Performance Summary")

        st.dataframe(
            release_summary.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # -----------------------------------------
        # 2. DURATION VS CHART LONGEVITY
        # -----------------------------------------

        st.subheader("Song Duration vs Chart Longevity")

        duration_data = release_data.copy()

        if "duration_ms_conflict" in duration_data.columns:

            duration_data = duration_data[
                duration_data["duration_ms_conflict"] == False
            ].copy()

        duration_data["duration_ms"] = pd.to_numeric(
            duration_data["duration_ms"],
            errors="coerce"
        )

        duration_data = duration_data.dropna(
            subset=["duration_ms"]
        )

        if not duration_data.empty:

            duration_track_summary = (
                duration_data.groupby(
                    ["track_key", "song", "artist"],
                    as_index=False
                )
                .agg(
                    duration_ms=("duration_ms", "first"),
                    observed_chart_days=("date", "nunique"),
                    average_popularity=("popularity", "mean"),
                    album_type=("album_type", "first")
                )
            )

            duration_track_summary["duration_minutes"] = (
                duration_track_summary["duration_ms"] / 60000
            )

            fig3 = px.scatter(
                duration_track_summary,
                x="duration_minutes",
                y="observed_chart_days",
                color="album_type",
                hover_name="song",
                hover_data={
                    "artist": True,
                    "duration_minutes": ":.2f",
                    "observed_chart_days": True,
                    "average_popularity": ":.2f",
                    "album_type": True
                },
                title="Song Duration vs Observed Chart Days",
                labels={
                    "duration_minutes": "Duration (Minutes)",
                    "observed_chart_days": "Observed Chart Days",
                    "album_type": "Release Type"
                }
            )

            fig3.update_layout(height=520)

            st.plotly_chart(fig3, use_container_width=True)

            st.caption(
                "Each point represents one track, not one chart snapshot."
            )

            st.subheader("Duration Analysis Data")

            st.dataframe(
                duration_track_summary[
                    [
                        "song",
                        "artist",
                        "duration_minutes",
                        "observed_chart_days",
                        "average_popularity",
                        "album_type"
                    ]
                ].round(2).sort_values(
                    "observed_chart_days",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No consistent duration records are available.")

        st.divider()

        # -----------------------------------------
        # 3. ASSOCIATED RELEASE SIZE ANALYSIS
        # -----------------------------------------

        st.subheader("Associated Release Track Count vs Longevity")

        size_data = release_data.copy()

        if "total_tracks_conflict" in size_data.columns:

            size_data = size_data[
                size_data["total_tracks_conflict"] == False
            ].copy()

        size_data["total_tracks"] = pd.to_numeric(
            size_data["total_tracks"],
            errors="coerce"
        )

        size_data = size_data.dropna(
            subset=["total_tracks"]
        )

        if not size_data.empty:

            size_track_summary = (
                size_data.groupby(
                    ["track_key", "song", "artist"],
                    as_index=False
                )
                .agg(
                    total_tracks=("total_tracks", "first"),
                    observed_chart_days=("date", "nunique"),
                    average_popularity=("popularity", "mean"),
                    album_type=("album_type", "first")
                )
            )

            fig4 = px.scatter(
                size_track_summary,
                x="total_tracks",
                y="observed_chart_days",
                color="album_type",
                hover_name="song",
                hover_data={
                    "artist": True,
                    "total_tracks": True,
                    "observed_chart_days": True,
                    "average_popularity": ":.2f",
                    "album_type": True
                },
                title="Associated Release Size vs Observed Chart Days",
                labels={
                    "total_tracks": "Tracks in Associated Release",
                    "observed_chart_days": "Observed Chart Days",
                    "album_type": "Release Type"
                }
            )

            fig4.update_layout(height=520)

            st.plotly_chart(fig4, use_container_width=True)

            st.caption(
                "Release track count refers to the associated release, "
                "not the number of songs in the Spain Top 50 chart. "
                "Each point represents one track."
            )

            st.subheader("Release Size Analysis Data")

            st.dataframe(
                size_track_summary.sort_values(
                    "observed_chart_days",
                    ascending=False
                ).round(2),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No consistent release track-count records are available."
            )

        st.divider()

        st.caption(
            "Tracks with conflicting metadata were excluded from the "
            "relevant comparisons. These analyses describe associations "
            "and do not establish that release type, duration or release "
            "size causes longer chart presence."
        )


# =========================================================
# 13. PLAYLIST CHURN
# =========================================================

elif page == "Playlist Churn":

    st.header("Playlist Churn and Stability")

    if daily.empty:

        st.warning("No churn data is available for the selected date range.")

    else:

        # -----------------------------------------
        # 1. OVERALL PLAYLIST STABILITY
        # -----------------------------------------

        st.subheader("Overall Playlist Performance")

        average_turnover = daily["turnover_rate"].mean()
        average_retention = 100 - average_turnover
        maximum_turnover = daily["turnover_rate"].max()

        col1, col2, col3 = st.columns(3)

        with col1:
            with st.container(border=True):
                st.metric(
                    "Average Turnover",
                    f"{average_turnover:.2f}%"
                )

        with col2:
            with st.container(border=True):
                st.metric(
                    "Average Retention",
                    f"{average_retention:.2f}%"
                )

        with col3:
            with st.container(border=True):
                st.metric(
                    "Maximum Turnover",
                    f"{maximum_turnover:.2f}%"
                )

        st.caption(
            "Retention is calculated as 100% minus turnover. "
            "These are mathematically related measures."
        )

        st.divider()

        # -----------------------------------------
        # 2. TURNOVER TREND
        # -----------------------------------------

        st.subheader("Playlist Turnover Over Time")

        daily_sorted = daily.sort_values("date").copy()

        fig1 = px.line(
            daily_sorted,
            x="date",
            y="turnover_rate",
            markers=True,
            title="Snapshot-to-Snapshot Playlist Turnover",
            labels={
                "date": "Snapshot Date",
                "turnover_rate": "Turnover Rate (%)"
            },
            hover_data={
                "new_entries": True,
                "exits": True,
                "retained_tracks": True
            }
        )

        fig1.update_traces(
            line=dict(width=2),
            marker=dict(size=7),
            hovertemplate=(
                "<b>Date: %{x|%d %b %Y}</b><br>"
                "Turnover: %{y:.2f}%<br>"
                "New Entries: %{customdata[0]}<br>"
                "Exits: %{customdata[1]}<br>"
                "Retained Tracks: %{customdata[2]}"
                "<extra></extra>"
            )
        )

        fig1.update_layout(height=480)

        st.plotly_chart(fig1, use_container_width=True)

        st.divider()

        # -----------------------------------------
        # 3. MONTHLY CHURN AND STABILITY
        # -----------------------------------------

        st.subheader("Monthly Playlist Churn")

        monthly = data["monthly"].copy()

        if "month" in monthly.columns:

            monthly["month_date"] = pd.to_datetime(
                monthly["month"].astype(str),
                errors="coerce"
            )

            monthly = monthly.dropna(
                subset=["month_date"]
            )

            start_month = pd.Timestamp(start_date).to_period("M")
            end_month = pd.Timestamp(end_date).to_period("M")

            monthly_period = monthly["month_date"].dt.to_period("M")

            monthly = monthly[
                (monthly_period >= start_month)
                & (monthly_period <= end_month)
            ].copy()

            monthly = monthly.sort_values("month_date")

            if not monthly.empty:

                col1, col2 = st.columns(2)

                with col1:

                    fig2 = px.bar(
                        monthly,
                        x="month",
                        y="monthly_churn_rate",
                        text="monthly_churn_rate",
                        title="Monthly Churn Rate",
                        labels={
                            "month": "Month",
                            "monthly_churn_rate": "Churn Rate (%)"
                        },
                        hover_data=[
                            "total_entries",
                            "total_exits",
                            "snapshot_comparisons"
                        ]
                    )

                    fig2.update_traces(
                        texttemplate="%{text:.2f}%",
                        textposition="outside"
                    )

                    fig2.update_layout(
                        height=430,
                        showlegend=False
                    )

                    st.plotly_chart(
                        fig2,
                        use_container_width=True
                    )

                with col2:

                    fig3 = px.bar(
                        monthly,
                        x="month",
                        y="monthly_stability_index",
                        text="monthly_stability_index",
                        title="Monthly Stability Index",
                        labels={
                            "month": "Month",
                            "monthly_stability_index": "Stability Index (%)"
                        }
                    )

                    fig3.update_traces(
                        texttemplate="%{text:.2f}%",
                        textposition="outside"
                    )

                    fig3.update_layout(
                        height=430,
                        showlegend=False
                    )

                    st.plotly_chart(
                        fig3,
                        use_container_width=True
                    )

                st.divider()

                # -----------------------------------------
                # 4. MONTHLY ENTRIES AND EXITS
                # -----------------------------------------

                st.subheader("Monthly Entries vs Exits")

                fig4 = go.Figure()

                fig4.add_trace(
                    go.Bar(
                        x=monthly["month"],
                        y=monthly["total_entries"],
                        name="Total Entries"
                    )
                )

                fig4.add_trace(
                    go.Bar(
                        x=monthly["month"],
                        y=monthly["total_exits"],
                        name="Total Exits"
                    )
                )

                fig4.update_layout(
                    title="Monthly Playlist Movement",
                    xaxis_title="Month",
                    yaxis_title="Number of Tracks",
                    barmode="group",
                    height=450,
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig4,
                    use_container_width=True
                )

                st.divider()

                # -----------------------------------------
                # 5. MONTHLY SUMMARY TABLE
                # -----------------------------------------

                st.subheader("Monthly Churn Summary")

                monthly_columns = [
                    "month",
                    "snapshot_comparisons",
                    "total_entries",
                    "total_exits",
                    "average_retained_tracks",
                    "average_retention_rate",
                    "average_turnover_rate",
                    "maximum_turnover_rate",
                    "monthly_churn_rate",
                    "monthly_stability_index"
                ]

                available_columns = [
                    col for col in monthly_columns
                    if col in monthly.columns
                ]

                st.dataframe(
                    monthly[available_columns].round(2),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No monthly churn records are available for this period."
                )

        else:

            st.warning("The monthly dataset does not contain a month column.")

        st.divider()

        # -----------------------------------------
        # 6. DAILY MOVEMENT DETAILS
        # -----------------------------------------

        st.subheader("Daily Playlist Stability Details")

        st.dataframe(
            daily_sorted.sort_values(
                "date",
                ascending=False
            ).round(2),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Monthly churn and stability are based on available snapshot "
            "comparisons. Missing calendar dates should not be interpreted "
            "as confirmed playlist exits."
        )


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "Spain Top 50 Music Analytics | "
    "Content Maturity, Release Lifecycle & Playlist Rotation"
)
