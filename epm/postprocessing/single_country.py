"""
Generate single-country input files from a regional model run.

This module creates the necessary input files to run a single-country model
using border prices extracted from a full regional run. Neighboring countries
become external zones (zext) with fixed prices from pHourlyPrice.

Usage:
    After a regional run with --focus_country <country>, this generates:
    - config_<country>.csv: Modified config pointing to single-country files
    - single_country_<country>/: Folder with modified trade files
        - zcmap_<country>.csv: Only zones belonging to focus country
        - zext_<country>.csv: Neighbors as external zones
        - pTradePrice_<country>.csv: Border prices from pHourlyPrice. By default the scarcity
          hours (price above the most expensive generator of the region, i.e. set by unserved
          energy or a reserve penalty) take the higher of the neighbour's most expensive
          generator and its highest normal price, so the border is not priced at VoLL
        - border_price_cap_<country>.csv: Threshold, replacement and hours replaced
        - pExtTransferLimit_<country>.csv: Border capacities
        - pExtTradeEnergy_<country>.csv: Seasonal traded volumes per border and direction
          (GWh), used as caps by the single-country model (eExtTradeEnergyImport/Export)
        - pTransferLimit_<country>.csv: Internal transmission only
        - pSettings_<country>.csv: Regional settings with internal exchange off and external
          exchange on (kept if it already exists)
"""

import logging
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


def _filter_to_scenario(df: pd.DataFrame, scenario_reference: str) -> pd.DataFrame:
    """Filter DataFrame to reference scenario if scenario column exists."""
    if df is None or df.empty:
        return df
    if 'scenario' not in df.columns:
        return df

    scenarios = df['scenario'].unique()
    if scenario_reference in scenarios:
        return df[df['scenario'] == scenario_reference].copy()
    elif len(scenarios) > 0:
        return df[df['scenario'] == scenarios[0]].copy()
    return df


def identify_country_zones(zcmap_df: pd.DataFrame, country: str) -> list:
    """Get list of zones belonging to a country (a country can have multiple zones)."""
    return zcmap_df[zcmap_df['country'] == country]['zone'].tolist()


def _convert_zone_country_to_zcmap(zone_country_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pZoneCountry GDX data to zcmap format.

    pZoneCountry from GDX has columns: z, c, value (where value=1 indicates mapping)
    zcmap format needs: z, c
    """
    df = zone_country_df.copy()

    # Filter to rows where value=1 (the mapping exists)
    if 'value' in df.columns:
        df = df[df['value'] == 1]

    # Return only z and c columns
    return df[['zone', 'country']].drop_duplicates().reset_index(drop=True)


def identify_neighbors_from_gdx(
    transmission_capacity_df: pd.DataFrame,
    country_zones: list,
    scenario_reference: str = 'baseline'
) -> list:
    """
    Identify neighboring zones from pTransmissionCapacity (GDX results).

    A neighbor is a zone that has a transmission link to a country zone
    but is not itself a country zone. Using pTransmissionCapacity ensures
    we capture both existing and new (committed/candidate) transmission.

    Args:
        transmission_capacity_df: DataFrame with pTransmissionCapacity from GDX
        country_zones: List of zones belonging to the focus country
        scenario_reference: Scenario to filter on

    Returns:
        List of neighboring zone names
    """
    if transmission_capacity_df is None or transmission_capacity_df.empty:
        return []

    df = _filter_to_scenario(transmission_capacity_df, scenario_reference)

    neighbors = set()
    for _, row in df.iterrows():
        from_zone = row['zone']
        to_zone = row['z2']
        # If one side is in country and the other is not, it's a neighbor
        if from_zone in country_zones and to_zone not in country_zones:
            neighbors.add(to_zone)
        elif to_zone in country_zones and from_zone not in country_zones:
            neighbors.add(from_zone)

    return list(neighbors)


def generate_single_country_inputs(
    folder_input: Path,
    folder_output: Path,
    country: str,
    hourly_price_df: pd.DataFrame = None,
    transmission_capacity_df: pd.DataFrame = None,
    ext_transfer_limit_df: pd.DataFrame = None,
    trade_price_df: pd.DataFrame = None,
    zone_country_df: pd.DataFrame = None,
    scenario_reference: str = 'baseline',
    interchange_season_df: pd.DataFrame = None,
    interchange_external_season_df: pd.DataFrame = None,
    zone_max_cost_df: pd.DataFrame = None,
    cap_border_prices: bool = True
) -> None:
    """
    Generate single-country input files from regional run results.

    Args:
        folder_input: Path to the regional input folder
        folder_output: Path to the regional output folder (with pHourlyPrice)
        country: Focus country code (e.g., 'DRC')
        hourly_price_df: DataFrame with pHourlyPrice data from GDX (for neighbor zones)
        transmission_capacity_df: DataFrame with pTransmissionCapacity from GDX
        ext_transfer_limit_df: DataFrame with pExtTransferLimit from GDX
        trade_price_df: DataFrame with pTradePrice from GDX (for existing external zones)
        zone_country_df: DataFrame with pZoneCountry from GDX (zone to country mapping)
        scenario_reference: Reference scenario to use for prices (default: 'baseline')
        interchange_season_df: pInterchangeSeason from GDX (seasonal flows between zones, GWh)
        interchange_external_season_df: pInterchangeExternalSeason from GDX (GWh)
        zone_max_cost_df: pZoneMaxVarCost from GDX (highest generator cost by zone, USD/MWh)
        cap_border_prices: Cap neighbour prices at their most expensive generator cost
    """
    country_lower = country.lower()
    single_country_dir = folder_input / f"single_country_{country_lower}"
    single_country_dir.mkdir(exist_ok=True)

    # Get zone-country mapping from GDX (source of truth)
    if zone_country_df is None or zone_country_df.empty:
        raise ValueError("pZoneCountry data from GDX is required")

    zcmap_df = _convert_zone_country_to_zcmap(zone_country_df)

    # Identify country zones
    country_zones = identify_country_zones(zcmap_df, country)
    if not country_zones:
        raise ValueError(f"No zones found for country '{country}' in zcmap.csv")

    # Identify neighbors from GDX transmission capacity data
    neighbors = identify_neighbors_from_gdx(
        transmission_capacity_df, country_zones, scenario_reference
    )
    logger.info(f"Country zones for {country}: {country_zones}")
    logger.info(f"Neighboring zones (from pTransmissionCapacity): {neighbors}")

    # 1. Generate zcmap_<country>.csv - all zones belonging to focus country
    zcmap_country = zcmap_df[zcmap_df['country'] == country].copy()
    # Rename to output format (short names for GAMS input)
    zcmap_country = zcmap_country.rename(columns={'zone': 'z', 'country': 'c'})
    zcmap_country.to_csv(
        single_country_dir / f"zcmap_{country_lower}.csv",
        index=False
    )

    # 2. Generate zext_<country>.csv - neighbors + existing external zones
    existing_zext_path = folder_input / "trade" / "zext.csv"
    if existing_zext_path.exists():
        existing_zext_df = pd.read_csv(existing_zext_path)
        # Handle both 'z' (legacy) and 'zext' (correct) column names
        col = 'zext' if 'zext' in existing_zext_df.columns else 'z'
        existing_zext = existing_zext_df[col].tolist()
    else:
        existing_zext = []

    all_zext = list(set(neighbors + existing_zext))
    zext_df = pd.DataFrame({'zext': all_zext})
    zext_df.to_csv(
        single_country_dir / f"zext_{country_lower}.csv",
        index=False
    )

    # 3. Generate pTransferLimit_<country>.csv - internal transmission only
    seasons = None
    if hourly_price_df is not None and 'season' in hourly_price_df.columns:
        seasons = sorted(hourly_price_df['season'].astype(str).unique().tolist())
    _generate_internal_transfer_limit(
        transmission_capacity_df, country_zones, single_country_dir, country_lower, scenario_reference,
        seasons=seasons
    )

    # 4. Generate pExtTransferLimit_<country>.csv - border capacities
    border_grid = _generate_ext_transfer_limit_from_gdx(
        transmission_capacity_df,
        ext_transfer_limit_df,
        hourly_price_df,
        country_zones,
        single_country_dir,
        country_lower,
        scenario_reference
    )

    # 5. Generate pTradePrice_<country>.csv
    # - Use pHourlyPrice for neighbors (zones that were internal in regional model)
    # - Use pTradePrice for existing external zones (like SAPP)
    price_cap_df = None
    if cap_border_prices:
        price_cap_df = _zone_price_cap(zone_max_cost_df, scenario_reference)
        if price_cap_df is None:
            logger.warning("pZoneMaxVarCost not in the results (regional run made before it was "
                           "reported): border prices are NOT capped.")
    _generate_trade_price(
        folder_output, neighbors, existing_zext, single_country_dir, country_lower,
        hourly_price_df, trade_price_df, scenario_reference, price_cap_df
    )

    # 6. Generate pExtTradeEnergy_<country>.csv - seasonal volumes traded in the regional run
    has_volumes = _generate_ext_trade_energy(
        border_grid, interchange_season_df, interchange_external_season_df,
        country_zones, single_country_dir, country_lower, scenario_reference
    )

    # 7. Generate pSettings_<country>.csv - internal exchange off, external exchange on
    has_settings = _generate_country_settings(folder_input, single_country_dir, country_lower,
                                              n_zones=len(country_zones))

    # 8. Generate config_<country>.csv
    _generate_config(folder_input, single_country_dir, country_lower,
                     has_volumes=has_volumes, has_settings=has_settings)

    logger.info(f"Single-country inputs generated in: {single_country_dir}")
    logger.info(f"Config file: {folder_input / f'config_{country_lower}.csv'}")


def _generate_internal_transfer_limit(
    transmission_capacity_df: pd.DataFrame,
    country_zones: list,
    output_dir: Path,
    country_lower: str,
    scenario_reference: str = 'baseline',
    seasons: list = None
) -> None:
    """Generate pTransferLimit for internal transmission only (within country zones)."""
    if transmission_capacity_df is None or transmission_capacity_df.empty:
        pd.DataFrame(columns=['z', 'z2', 'q']).to_csv(
            output_dir / f"pTransferLimit_{country_lower}.csv",
            index=False
        )
        return

    df = _filter_to_scenario(transmission_capacity_df, scenario_reference)

    # Filter to internal links only (both zones in country)
    internal = df[
        (df['zone'].isin(country_zones)) &
        (df['z2'].isin(country_zones))
    ].copy()

    if internal.empty:
        pd.DataFrame(columns=['z', 'z2', 'q']).to_csv(
            output_dir / f"pTransferLimit_{country_lower}.csv",
            index=False
        )
        return

    # pTransmissionCapacity is (zone, z2, year) - need to pivot to wide format with year columns
    pivoted = internal.pivot_table(
        index=['zone', 'z2'],
        columns='year',
        values='value',
        aggfunc='first',
        observed=True
    ).reset_index()

    # pTransmissionCapacity is yearly: the same capacity in every season (the model
    # requires each corridor to have all seasons)
    pivoted = pd.concat(
        [pivoted.assign(q=season) for season in (seasons or ['Q1'])], ignore_index=True
    )

    # Rename to output format (short names for GAMS input)
    pivoted = pivoted.rename(columns={'zone': 'z'})

    # Reorder columns
    year_cols = [c for c in pivoted.columns if c not in ['z', 'z2', 'q']]
    pivoted = pivoted[['z', 'z2', 'q'] + year_cols]

    pivoted.to_csv(
        output_dir / f"pTransferLimit_{country_lower}.csv",
        index=False
    )


def _generate_ext_transfer_limit_from_gdx(
    transmission_capacity_df: pd.DataFrame,
    ext_transfer_limit_df: pd.DataFrame,
    hourly_price_df: pd.DataFrame,
    country_zones: list,
    output_dir: Path,
    country_lower: str,
    scenario_reference: str = 'baseline'
) -> None:
    """
    Generate pExtTransferLimit from GDX data.

    Combines two sources:
    1. pTransmissionCapacity - for cross-border internal transmission (z to z2)
    2. pExtTransferLimit - for existing external zone connections (z to zext)
    """
    ext_transfer_rows = []

    # Extract seasons from pHourlyPrice
    if hourly_price_df is None or hourly_price_df.empty or 'season' not in hourly_price_df.columns:
        raise ValueError("pHourlyPrice data with 'season' column is required to extract seasons")
    seasons = sorted(hourly_price_df['season'].unique().tolist())

    # 1. Process cross-border internal transmission from pTransmissionCapacity
    if transmission_capacity_df is not None and not transmission_capacity_df.empty:
        df = _filter_to_scenario(transmission_capacity_df, scenario_reference)

        # Extract cross-border links (one zone in country, one not)
        cross_border = df[
            ((df['zone'].isin(country_zones)) & (~df['z2'].isin(country_zones))) |
            ((~df['zone'].isin(country_zones)) & (df['z2'].isin(country_zones)))
        ]

        # Pivot to get year columns
        if not cross_border.empty:
            pivoted = cross_border.pivot_table(
                index=['zone', 'z2'],
                columns='year',
                values='value',
                aggfunc='first',
                observed=True
            ).reset_index()

            year_cols = [c for c in pivoted.columns if c not in ['zone', 'z2']]

            for _, row in pivoted.iterrows():
                from_zone = row['zone']
                to_zone = row['z2']

                if from_zone in country_zones:
                    # Export: from country zone to neighbor
                    internal_zone = from_zone
                    external_zone = to_zone
                    direction = 'Export'
                else:
                    # Import: from neighbor to country zone
                    internal_zone = to_zone
                    external_zone = from_zone
                    direction = 'Import'

                # pTransmissionCapacity is yearly - replicate for all seasons
                for season in seasons:
                    ext_row = {
                        'z': internal_zone,
                        'zext': external_zone,
                        'q': season,
                        'type': direction
                    }
                    for yr in year_cols:
                        ext_row[yr] = row[yr]

                    ext_transfer_rows.append(ext_row)

    # 2. Process existing external zone connections from pExtTransferLimit
    if ext_transfer_limit_df is not None and not ext_transfer_limit_df.empty:
        df = _filter_to_scenario(ext_transfer_limit_df, scenario_reference)

        # Find the direction column (could be 'attribute', 'uni_0', etc.)
        direction_col = None
        for col in ['attribute', 'uni_0', 'Import-Export', 'direction', 'type']:
            if col in df.columns:
                direction_col = col
                break

        # Filter to links connected to country zones
        country_ext = df[df['zone'].isin(country_zones)]

        if not country_ext.empty:
            # GDX data is in long format - need to pivot to wide format with year columns
            # Group by zone, zext, season, direction and pivot on year
            pivot_cols = ['zone', 'zext', 'season']
            if direction_col:
                pivot_cols.append(direction_col)

            pivoted = country_ext.pivot_table(
                index=pivot_cols,
                columns='year',
                values='value',
                aggfunc='first',
                observed=True
            ).reset_index()

            year_cols = [c for c in pivoted.columns if c not in pivot_cols]

            for _, row in pivoted.iterrows():
                ext_row = {
                    'z': row['zone'],
                    'zext': row['zext'],
                    'q': row['season'],
                    'type': row[direction_col] if direction_col else 'Import'
                }
                for yr in year_cols:
                    ext_row[yr] = row[yr]

                ext_transfer_rows.append(ext_row)

    # Write output
    if not ext_transfer_rows:
        logger.warning("No cross-border transmission found for pExtTransferLimit.")
        empty = pd.DataFrame(columns=['z', 'zext', 'q', 'type'])
        empty.to_csv(
            output_dir / f"pExtTransferLimit_{country_lower}.csv",
            index=False
        )
        return empty

    ext_transfer_df = pd.DataFrame(ext_transfer_rows)
    ext_transfer_df.to_csv(
        output_dir / f"pExtTransferLimit_{country_lower}.csv",
        index=False
    )
    logger.info(f"Generated pExtTransferLimit with {len(ext_transfer_df)} rows")
    return ext_transfer_df


def _generate_trade_price(
    folder_output: Path,
    neighbors: list,
    existing_zext: list,
    output_dir: Path,
    country_lower: str,
    hourly_price_df: pd.DataFrame = None,
    trade_price_df: pd.DataFrame = None,
    scenario_reference: str = 'baseline',
    price_cap_df: pd.DataFrame = None
) -> None:
    """
    Generate pTradePrice for the single-country model.

    Combines two sources:
    1. pHourlyPrice - for neighbors (zones that were internal in regional model)
    2. pTradePrice - for existing external zones (like SAPP)

    Args:
        folder_output: Path to output folder (used if hourly_price_df not provided)
        neighbors: List of neighbor zone names (from pTransmissionCapacity)
        existing_zext: List of existing external zones (from zext.csv)
        output_dir: Directory to write the output file
        country_lower: Lowercase country name for file naming
        hourly_price_df: DataFrame with pHourlyPrice from GDX (for neighbor zones)
        trade_price_df: DataFrame with pTradePrice from GDX (for existing external zones)
        scenario_reference: Reference scenario to use for prices (default: 'baseline')
        price_cap_df: Cap on neighbour prices (zone, year, price_cap), None for no cap
    """
    result_dfs = []

    # 1. Process neighbors from pHourlyPrice
    if neighbors and hourly_price_df is not None and not hourly_price_df.empty:
        neighbor_df = _process_hourly_price_for_neighbors(
            hourly_price_df, neighbors, scenario_reference,
            price_cap_df=price_cap_df,
            cap_report_path=output_dir / f"border_price_cap_{country_lower}.csv"
        )
        if neighbor_df is not None:
            result_dfs.append(neighbor_df)

    # 2. Process existing external zones from pTradePrice
    if existing_zext and trade_price_df is not None and not trade_price_df.empty:
        existing_df = _process_trade_price_for_existing_zext(
            trade_price_df, existing_zext, scenario_reference
        )
        if existing_df is not None:
            result_dfs.append(existing_df)

    # Combine and write output
    if not result_dfs:
        logger.warning("No trade prices found for any external zones")
        pd.DataFrame(columns=['zext', 'q', 'd', 'y']).to_csv(
            output_dir / f"pTradePrice_{country_lower}.csv",
            index=False
        )
        return

    combined_df = pd.concat(result_dfs, ignore_index=True)
    combined_df.to_csv(
        output_dir / f"pTradePrice_{country_lower}.csv",
        index=False
    )
    logger.info(f"Generated pTradePrice with {len(combined_df)} rows")


def _process_hourly_price_for_neighbors(
    hourly_price_df: pd.DataFrame,
    neighbors: list,
    scenario_reference: str,
    price_cap_df: pd.DataFrame = None,
    cap_report_path: Path = None
) -> pd.DataFrame:
    """Convert pHourlyPrice to pTradePrice format for neighbor zones.

    With price_cap_df (zone, year, price_cap = most expensive generator of each zone), the
    scarcity hours are replaced (see _apply_price_cap): set by unserved energy (VoLL) or a
    reserve penalty, the single-country model would read them as a real export market.
    """
    df = _filter_to_scenario(hourly_price_df, scenario_reference)

    # Filter to neighbor zones
    neighbor_prices = df[df['zone'].isin(neighbors)].copy()

    if neighbor_prices.empty:
        logger.warning(f"No hourly prices found for neighbors {neighbors}")
        return None

    if price_cap_df is not None and not price_cap_df.empty:
        neighbor_prices = _apply_price_cap(neighbor_prices, price_cap_df, cap_report_path)

    try:
        # Pivot to wide format
        pivoted = neighbor_prices.pivot_table(
            index=['zone', 'season', 'day', 'year'],
            columns='t',
            values='value',
            aggfunc='first',
            observed=True
        ).reset_index()

        # Rename to output format (short names for GAMS input)
        pivoted = pivoted.rename(columns={'zone': 'zext', 'season': 'q', 'day': 'd', 'year': 'y'})

        # Ensure t columns have 't' prefix
        col_rename = {}
        for col in pivoted.columns:
            if col not in ['zext', 'q', 'd', 'y']:
                if not str(col).startswith('t'):
                    col_rename[col] = f't{col}'
        if col_rename:
            pivoted = pivoted.rename(columns=col_rename)

        # Reorder columns
        base_cols = ['zext', 'q', 'd', 'y']
        t_cols = sorted(
            [c for c in pivoted.columns if str(c).startswith('t')],
            key=lambda x: int(str(x)[1:])
        )
        return pivoted[base_cols + t_cols]

    except Exception as e:
        logger.warning(f"Could not process pHourlyPrice for neighbors: {e}")
        return None


def _process_trade_price_for_existing_zext(
    trade_price_df: pd.DataFrame,
    existing_zext: list,
    scenario_reference: str
) -> pd.DataFrame:
    """Extract pTradePrice entries for existing external zones."""
    df = _filter_to_scenario(trade_price_df, scenario_reference)

    # Filter to existing external zones
    existing_prices = df[df['zext'].isin(existing_zext)].copy()

    if existing_prices.empty:
        logger.warning(f"No trade prices found for existing zext {existing_zext}")
        return None

    try:
        # Pivot to wide format (same as pHourlyPrice)
        pivoted = existing_prices.pivot_table(
            index=['zext', 'season', 'day', 'year'],
            columns='t',
            values='value',
            aggfunc='first',
            observed=True
        ).reset_index()

        # Rename to output format (short names for GAMS input)
        pivoted = pivoted.rename(columns={'season': 'q', 'day': 'd', 'year': 'y'})

        # Ensure t columns have 't' prefix
        col_rename = {}
        for col in pivoted.columns:
            if col not in ['zext', 'q', 'd', 'y']:
                if not str(col).startswith('t'):
                    col_rename[col] = f't{col}'
        if col_rename:
            pivoted = pivoted.rename(columns=col_rename)

        # Reorder columns
        base_cols = ['zext', 'q', 'd', 'y']
        t_cols = sorted(
            [c for c in pivoted.columns if str(c).startswith('t')],
            key=lambda x: int(str(x)[1:])
        )
        return pivoted[base_cols + t_cols]

    except Exception as e:
        logger.warning(f"Could not process pTradePrice for existing zext: {e}")
        return None


def _positional(df: pd.DataFrame, names: list) -> pd.DataFrame:
    """Name the index columns of a GDX table by position (scenario and value kept)."""
    index_cols = [c for c in df.columns if c not in ('scenario', 'value')]
    if len(index_cols) != len(names):
        raise ValueError(f"Expected {len(names)} index columns, got {index_cols}")
    out = df.rename(columns=dict(zip(index_cols, names))).copy()
    for col in names:
        out[col] = out[col].astype(str)
    out['year'] = pd.to_numeric(out['year'].astype(str)).astype(int)
    return out


def _zone_price_cap(zone_max_cost_df: pd.DataFrame, scenario_reference: str) -> pd.DataFrame:
    """pZoneMaxVarCost as (zone, year, price_cap), or None when not available."""
    if zone_max_cost_df is None or zone_max_cost_df.empty:
        return None
    df = _positional(_filter_to_scenario(zone_max_cost_df, scenario_reference), ['zone', 'year'])
    return df.rename(columns={'value': 'price_cap'})[['zone', 'year', 'price_cap']]


def _apply_price_cap(prices: pd.DataFrame, price_cap_df: pd.DataFrame,
                     cap_report_path: Path = None) -> pd.DataFrame:
    """Replace the scarcity hours of neighbour prices and write a summary.

    A neighbour's hourly price is a scarcity price when it is above the most expensive
    generator of the whole regional system that year (no generator sets it: unserved energy
    or a reserve penalty does). Only those hours are changed. They take the higher of the
    neighbour's own most expensive generator and its highest non-scarcity price that year
    (falling back on the system threshold when neither exists). Prices set by water value or
    by trade, below the system threshold, are kept: a hydro zone whose own generators cost
    almost nothing keeps its regional price.
    """
    prices = prices.copy()
    key_zone = prices['zone'].astype(str)
    key_year = pd.to_numeric(prices['year'].astype(str)).astype(int)

    threshold_by_year = price_cap_df.groupby('year')['price_cap'].max()
    own_caps = price_cap_df.set_index(['zone', 'year'])['price_cap']
    threshold = pd.Series(key_year.map(threshold_by_year).to_numpy(), index=prices.index)
    own = pd.Series(
        own_caps.reindex(pd.MultiIndex.from_arrays([key_zone, key_year])).to_numpy(),
        index=prices.index
    )
    scarcity = threshold.notna() & (prices['value'] > threshold + 1e-6)

    normal_max = (prices['value'].where(~scarcity)
                  .groupby([key_zone, key_year]).transform('max'))
    replacement = pd.concat([own, normal_max], axis=1).max(axis=1, skipna=True)
    replacement = replacement.fillna(threshold)

    report = pd.DataFrame({
        'zext': key_zone, 'year': key_year,
        'system_threshold': threshold, 'own_max_gen_cost': own,
        'max_normal_price': normal_max, 'replacement_price': replacement.where(scarcity),
        'regional_price': prices['value'], 'scarcity': scarcity
    }).groupby(['zext', 'year'], observed=True).agg(
        system_threshold=('system_threshold', 'first'),
        own_max_gen_cost=('own_max_gen_cost', 'first'),
        max_normal_price=('max_normal_price', 'first'),
        max_regional_price=('regional_price', 'max'),
        replacement_price=('replacement_price', 'max'),
        hours_replaced=('scarcity', 'sum'),
        hours=('scarcity', 'size'),
    ).reset_index()
    report['share_hours_replaced'] = report['hours_replaced'] / report['hours']
    if cap_report_path is not None:
        report.to_csv(cap_report_path, index=False)

    logger.info(f"Border prices: {int(scarcity.sum())} of {len(prices)} hourly values above the "
                f"most expensive generator of the region replaced")
    prices.loc[scarcity, 'value'] = replacement[scarcity]
    return prices


def _generate_ext_trade_energy(
    border_grid: pd.DataFrame,
    interchange_season_df: pd.DataFrame,
    interchange_external_season_df: pd.DataFrame,
    country_zones: list,
    output_dir: Path,
    country_lower: str,
    scenario_reference: str = 'baseline'
) -> bool:
    """
    Write pExtTradeEnergy_<country>.csv: the seasonal energy (GWh) traded in the regional run
    on every border of the single-country model, by direction, as z, zext, q, type + years.

    Every border, season and direction of pExtTransferLimit gets a value: 0 where the regional
    run did not trade (the single-country model then cannot trade there either; the margin
    sExtTradeEnergyMargin in pSettings scales the caps but not a 0). Returns False, writing
    nothing, when the regional results do not report seasonal flows.
    """
    volumes = []
    if interchange_season_df is not None and not interchange_season_df.empty:
        df = _positional(_filter_to_scenario(interchange_season_df, scenario_reference),
                         ['zone', 'z2', 'q', 'year'])
        export = df[df['zone'].isin(country_zones) & ~df['z2'].isin(country_zones)]
        volumes.append(pd.DataFrame({'z': export['zone'], 'zext': export['z2'], 'q': export['q'],
                                     'type': 'Export', 'year': export['year'],
                                     'value': export['value']}))
        imports = df[~df['zone'].isin(country_zones) & df['z2'].isin(country_zones)]
        volumes.append(pd.DataFrame({'z': imports['z2'], 'zext': imports['zone'], 'q': imports['q'],
                                     'type': 'Import', 'year': imports['year'],
                                     'value': imports['value']}))
    if interchange_external_season_df is not None and not interchange_external_season_df.empty:
        df = _positional(_filter_to_scenario(interchange_external_season_df, scenario_reference),
                         ['z', 'zext', 'q', 'type', 'year'])
        volumes.append(df[df['z'].isin(country_zones)][['z', 'zext', 'q', 'type', 'year', 'value']])

    if not volumes:
        logger.warning("pInterchangeSeason / pInterchangeExternalSeason not in the results "
                       "(regional run made before they were reported): pExtTradeEnergy not written, "
                       "border volumes are NOT capped.")
        return False

    volumes = pd.concat(volumes, ignore_index=True)
    volumes = volumes.groupby(['z', 'zext', 'q', 'type', 'year'], as_index=False)['value'].sum()

    keys = ['z', 'zext', 'q', 'type']
    if border_grid is not None and not border_grid.empty:
        year_cols = [c for c in border_grid.columns if c not in keys]
        grid = border_grid.melt(id_vars=keys, value_vars=year_cols, var_name='year')[keys + ['year']]
        grid['year'] = pd.to_numeric(grid['year'].astype(str)).astype(int)
        grid[keys] = grid[keys].astype(str)
        grid = grid.drop_duplicates()
        volumes = grid.merge(volumes, on=keys + ['year'], how='outer')
    volumes['value'] = volumes['value'].fillna(0).round(4)

    table = volumes.pivot_table(index=keys, columns='year', values='value',
                                aggfunc='sum', fill_value=0).reset_index()
    table.columns.name = None
    table.to_csv(output_dir / f"pExtTradeEnergy_{country_lower}.csv", index=False)
    logger.info(f"Generated pExtTradeEnergy with {len(table)} rows")
    return True


def _generate_country_settings(
    folder_input: Path,
    single_country_dir: Path,
    country_lower: str,
    n_zones: int = 1
) -> bool:
    """
    Write pSettings_<country>.csv: the regional settings with external exchange on, the
    borders of the country being external zones, and internal exchange off for a country of
    a single zone (on otherwise, between its own zones). An existing file is kept, as it may
    hold changes made by hand. Returns False when no settings file is found.
    """
    target = single_country_dir / f"pSettings_{country_lower}.csv"
    if target.exists():
        logger.info(f"Keeping existing {target}")
        return True

    config_df = pd.read_csv(folder_input / "config.csv")
    row = config_df[config_df['paramNames'] == 'pSettings']
    if row.empty or pd.isna(row['file'].iloc[0]):
        logger.warning("No pSettings in config.csv: pSettings_<country>.csv not written")
        return False
    settings = pd.read_csv(folder_input / row['file'].iloc[0], encoding='utf-8-sig', dtype=str)
    key_col = next((c for c in settings.columns
                    if settings[c].astype(str).eq('fEnableInternalExchange').any()), None)
    if key_col is None:
        logger.warning("pSettings has no fEnableInternalExchange row: pSettings_<country>.csv not written")
        return False
    value_col = settings.columns[list(settings.columns).index(key_col) + 1]

    # The regional run had no hourly share limit on the flows that now cross external borders
    overrides = {'fEnableInternalExchange': '1' if n_zones > 1 else '0', 'fEnableExternalExchange': '1',
                 'sMaxHourlyImportExternalShare': '1', 'sMaxHourlyExportExternalShare': '1'}
    for key, value in overrides.items():
        mask = settings[key_col] == key
        if mask.any():
            settings.loc[mask, value_col] = value
        else:
            new_row = {c: '' for c in settings.columns}
            new_row[key_col], new_row[value_col] = key, value
            settings = pd.concat([settings, pd.DataFrame([new_row])], ignore_index=True)
    settings.to_csv(target, index=False)
    return True


def _generate_config(
    folder_input: Path,
    single_country_dir: Path,
    country_lower: str,
    has_volumes: bool = False,
    has_settings: bool = False
) -> None:
    """Generate modified config file pointing to single-country files."""
    config_path = folder_input / "config.csv"
    config_df = pd.read_csv(config_path)

    # Relative path from folder_input to single_country_dir
    rel_path = f"single_country_{country_lower}"

    # Update file paths for trade-related parameters
    path_updates = {
        'zcmap': f'{rel_path}/zcmap_{country_lower}.csv',
        'zext': f'{rel_path}/zext_{country_lower}.csv',
        'pTransferLimit': f'{rel_path}/pTransferLimit_{country_lower}.csv',
        'pExtTransferLimit': f'{rel_path}/pExtTransferLimit_{country_lower}.csv',
        'pTradePrice': f'{rel_path}/pTradePrice_{country_lower}.csv',
    }
    if has_settings:
        path_updates['pSettings'] = f'{rel_path}/pSettings_{country_lower}.csv'
    added = {}
    if has_volumes:
        added['pExtTradeEnergy'] = (
            'Seasonal trade cap per external border and direction from the regional run (Unit: GWh)',
            f'{rel_path}/pExtTradeEnergy_{country_lower}.csv')

    for param, new_path in path_updates.items():
        mask = config_df['paramNames'] == param
        if mask.any():
            config_df.loc[mask, 'file'] = new_path

    for param, (description, new_path) in added.items():
        mask = config_df['paramNames'] == param
        if mask.any():
            config_df.loc[mask, 'file'] = new_path
        else:
            # Placed right after pExtTransferLimit, or at the end
            row = pd.DataFrame([{c: '' for c in config_df.columns}])
            row[config_df.columns[0]] = description
            row['paramNames'], row['file'] = param, new_path
            anchor = config_df.index[config_df['paramNames'] == 'pExtTransferLimit']
            pos = (anchor[0] + 1) if len(anchor) else len(config_df)
            config_df = pd.concat([config_df.iloc[:pos], row, config_df.iloc[pos:]],
                                  ignore_index=True)

    config_df.to_csv(
        folder_input / f"config_{country_lower}.csv",
        index=False
    )


if __name__ == "__main__":
    # Example usage for testing
    import sys

    if len(sys.argv) < 4:
        print("Usage: python single_country.py <folder_input> <folder_output> <country>")
        print("Example: python single_country.py epm/input/data_test epm/output/data_test DRC")
        print("\nNote: This script now expects GDX data to be passed programmatically.")
        print("For standalone testing, use the postprocessing module with --focus_country.")
        sys.exit(1)

    folder_input = Path(sys.argv[1])
    folder_output = Path(sys.argv[2])
    country = sys.argv[3]

    # Note: For standalone use, GDX data would need to be loaded separately
    generate_single_country_inputs(folder_input, folder_output, country)
