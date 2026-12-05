    st.subheader("Dual-Use Residential Liveability Index (RLI)")

    st.markdown(
        "RLI re-weights the spatial framework around healthcare, "
        "education, transit and green-space accessibility."
    )

    rli_df = ranked_df.sort_values(
        "rli_score", ascending=False
    )

    st.dataframe(
        rli_df[
            [
                "node_id", "ward_morphology", "anchors_500m",
                "transit_dist_m", "rli_score", "svi_score",
            ]
        ].head(50),
        use_container_width=True,
        hide_index=True,
    )

    fig_rli = px.scatter(
        ranked_df,
        x="svi_score",
        y="rli_score",
        color="market_archetype",
        hover_name="node_id",
        title="Commercial viability versus residential liveability",
    )
    st.plotly_chart(fig_rli, use_container_width=True)

    st.divider()
    st.subheader("Micro-logistics route demonstration")

    st.warning(
        "This is a nearest-neighbour straight-line route baseline. "
        "It is not a road-network CVRP solver and does not enforce "
        "vehicle capacity or time windows."
    )

    max_stops = min(40, len(ranked_df))
    default_stops = min(15, max_stops)

    number_of_stops = st.slider(
        "High-ranked replenishment stops",
        min_value=2,
        max_value=max_stops,
        value=max(2, default_stops),
    )

    stops_df = ranked_df.head(number_of_stops)
    depot_lat = float(stops_df["lat"].mean())
    depot_lon = float(stops_df["lon"].mean())

    route_df, route_distance = greedy_route(
        stops_df, depot_lat, depot_lon
    )

    st.metric(
        "Greedy route distance (straight-line estimate)",
        f"{route_distance / 1000:.2f} km",
    )

    st.dataframe(
        route_df[
            [
                "node_id", "lat", "lon",
                "pred_daily_demand", "svi_score",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


# 6. Downloads
with tabs[5]:
    st.subheader("Download research outputs")

    risk_summary = (
        ranked_df.groupby("risk_tier", observed=False)
        .size()
        .reset_index(name="Number of Sites")
    )

    st.download_button(
        "Download complete site rankings (CSV)",
        data=ranked_df.to_csv(index=False).encode("utf-8"),
        file_name="site_viability_rankings.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download complete site rankings (Excel)",
        data=make_excel_bytes(ranked_df, risk_summary),
        file_name="site_viability_rankings.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Current data preview")
    st.dataframe(
        ranked_df.head(25),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------
# Research limitations and provenance
# ---------------------------------------------------------------------

st.divider()
st.caption(
    "Research-use notice: OpenStreetMap may omit informal vendors and "
    "businesses. Population, rent and demand are proxies unless verified "
    "datasets are uploaded. Synthetic demonstration data are not observed "
    "empirical evidence. SVI and RLI are screening indices and require "
    "local validation. The route demonstration is not a full CVRP solution."
)

