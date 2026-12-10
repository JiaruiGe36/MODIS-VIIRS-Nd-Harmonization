#!/usr/bin/env python3
"""Filter VIIRS Nd retrievals and collocate them with MODIS observations.

Inputs are precomputed Nd retrievals, not native Level-2 satellite products.
MODIS: CSV with an exported index and HHMM observation times.
VIIRS: MATLAB files containing the matrix `results`, with decimal-hour times.
Outputs: paired MODIS_matched_all_YEAR.csv and NPP_matched_all_YEAR.csv.
The original nearest-neighbour metric and per-file matching are retained.
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.spatial import cKDTree
from global_land_mask import globe
from tqdm import tqdm

# Scientific settings (as used in the supplied implementation).
GRID_TOLERANCE = 0.015  # degrees from the 1-degree grid centre
OCEAN_HALF_WIDTH = 0.5  # degrees
SPATIAL_TOLERANCE = 0.2  # degrees, strict inequality
TIME_TOLERANCE = 30  # minutes, strict inequality
MIN_PIXELS = 10
MIN_CLOUD_FRACTION = 0.01
MAX_PHASE_REJECTION = 0.01

# Column order of the upstream VIIRS retrieval matrix.
VIIRS_COLUMNS = '''lat lon sst_mean alb_mean satZ_mean solZ_mean
 tau_90 clwp90 nd21_90 re21_90 n21_90 CF CF_refl06 refl_06_mintau
 Tbase_90 Ttop_90 Hbase_90 Htop_90 Ttop_err90 dTmin90 itd_found90
 Ttop_min n_px_scene Re21_phase_rejected_numbers Nd21_ori_90
 tau_CRE tau_rmse tau_average clwp_average nd_21_average re21_average
 Htop_90_NPP Htop_mean_NPP CF_product Ratio_14 Ttop_ave Ttop_90_NPP
 Ttop_mean_NPP Ptop_90_NPP Ptop_mean_NPP COD_90_NPP COD_mean_NPP
 tau_CRE_refl tau_90_refl tau_average_refl tau_rmse_refl tau_filtered_90
 tau_filtered_average clwp_filtered_90 re21_ori_average Re21_ori_90
 CF_filtered Tbase_filtered_90 Ttop_filtered_90 Hbase_filtered_90
 Htop_filtered_90 Ttop_filtered_err90 dTmin_filtered90 itd_found_filtered90
 Ttop_filtered_min n_px_scene_filtered clwp_filtered_average Nd21_ori_average
 Htop_filtered_90_NPP Htop_filtered_mean_NPP Ttop_filtered_90_NPP
 Ttop_filtered_mean_NPP Ptop_filtered_90_NPP Ptop_filtered_mean_NPP
 COD_filtered_90_NPP COD_filtered_mean_NPP mean_CloudPhase'''.split()
for suffix in (2, 3, 4):
    VIIRS_COLUMNS.extend(f'{name}_{suffix}' for name in '''Tbase_90 Ttop_90
 Hbase_90 Htop_90 Ttop_err90 dTmin90 itd_found90 Tbase_filtered_90
 Ttop_filtered_90 Hbase_filtered_90 Htop_filtered_90 Ttop_filtered_err90
 dTmin_filtered90 itd_found_filtered90 clwp90 nd21_90 re21_90 n21_90
 Nd21_ori_90 Ttop_90_NPP Ptop_90_NPP COD_90_NPP clwp_filtered_90
 Re21_ori_90 Htop_90_NPP Htop_filtered_90_NPP Ttop_filtered_90_NPP
 Ptop_filtered_90_NPP COD_filtered_90_NPP'''.split())
VIIRS_COLUMNS.extend('''year month day time pixel_num Htop90_ncep
 Htop90_ncep_extroplated Htop90_ncep_2 Htop90_ncep_extroplated_2
 Htop90_ncep_3 Htop90_ncep_extroplated_3 Htop90_ncep_4
 Htop90_ncep_extroplated_4 Year JulianDay time_ncep H_ncep P_ncep
 T_skin_ncep T2m_ncep Td_ncep RH_ncep U_ncep V_ncep W_dir W_spd LTSS
 omega@850mb Tlcl_ncep Hlcl_ncep H_inversion_start T_inversion_start
 deltaT_inversion delta_Theta'''.split())
for suffix in (2, 3, 4):
    VIIRS_COLUMNS.extend(f'{name}_{suffix}' for name in
                         ('H_inversion_start', 'T_inversion_start',
                          'deltaT_inversion', 'delta_Theta'))

_MODIS = None
_OCEAN_ONLY = False


def load_modis(path: Path) -> pd.DataFrame:
    """Read MODIS retrievals and convert HHMM to minutes since midnight."""
    df = pd.read_csv(path, index_col=0)
    required = {'lat', 'lon', 'Time', 'Julian_day', 'nd21_90'}
    if missing := required.difference(df.columns):
        raise ValueError(f'Missing MODIS columns: {sorted(missing)}')
    df['Time_min'] = (df['Time'] // 100) * 60 + df['Time'] % 100
    return df.dropna(subset=['nd21_90'])


def ocean_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Test the four corners of a nominal 1-degree scene for ocean."""
    delta = OCEAN_HALF_WIDTH
    result = np.ones(len(lat), dtype=bool)
    for dy, dx in ((delta, delta), (delta, -delta),
                   (-delta, delta), (-delta, -delta)):
        y, x = lat + dy, lon + dx
        y = np.where(y > 90, 180 - y, y)
        y = np.where(y < -90, 180 + y, y)
        x = np.where(x > 180, x - 360, x)
        x = np.where(x < -180, x + 360, x)
        result &= globe.is_ocean(y, x)
    return result


def filter_viirs(path: Path, ocean_only: bool = False) -> pd.DataFrame:
    """Apply the original scene-selection criteria to a VIIRS matrix."""
    data = np.real(loadmat(path)['results']).astype(float, copy=True)
    if data.ndim != 2 or data.shape[1] != len(VIIRS_COLUMNS):
        raise ValueError(f'{path}: expected {len(VIIRS_COLUMNS)} columns; got {data.shape}')
    data[data == -9999] = np.nan
    df = pd.DataFrame(data, columns=VIIRS_COLUMNS)
    df['lon'] = np.where(df['lon'] > 180, df['lon'] - 360, df['lon'])
    df['lon'] = np.where(df['lon'] < -180, df['lon'] + 360, df['lon'])
    keep = (
        (abs(df.lat - np.floor(df.lat) - 0.5) <= GRID_TOLERANCE)
        & (abs(df.lon - np.floor(df.lon) - 0.5) <= GRID_TOLERANCE)
        & df.dTmin90.between(-1, 1)
        & (df.n_px_scene >= MIN_PIXELS)
        & (df.CF_product >= MIN_CLOUD_FRACTION)
        & ((df.Ttop_min > 0) | (df.Re21_phase_rejected_numbers / df.n_px_scene
                               < MAX_PHASE_REJECTION))
    )
    df = df.loc[keep].copy()
    df['ocean_mask'] = ocean_mask(df.lat.to_numpy(), df.lon.to_numpy())
    return df.loc[df.ocean_mask].copy() if ocean_only else df


def collocate(viirs: pd.DataFrame, modis: pd.DataFrame) -> tuple:
    """Match each MODIS scene to the nearest VIIRS scene within this file.

    The legacy KD-tree uses unscaled latitude, longitude and minutes.
    Thresholds are applied after querying one nearest neighbour. Same-day
    and following-day candidates are considered, not preceding-day scenes.
    """
    viirs = viirs.dropna(subset=['nd21_90']).copy()
    viirs['Time_min'] = viirs['time'] * 60
    last_day = min(modis.Julian_day.max(), viirs.JulianDay.max())
    matched_mod, matched_viirs = [], []
    for day, dm in modis.groupby('Julian_day', sort=True):
        dn = viirs.loc[viirs.JulianDay == day]
        if day < last_day:
            next_day = viirs.loc[viirs.JulianDay == day + 1].copy()
            next_day['Time_min'] += 1440
            dn = pd.concat([dn, next_day], ignore_index=True)
        if dm.empty or dn.empty:
            continue
        cols = ['lat', 'lon', 'Time_min']
        m, n = dm[cols].to_numpy(), dn[cols].to_numpy()
        if not (np.isfinite(m).all() and np.isfinite(n).all()):
            raise ValueError('Non-finite collocation coordinates or times')
        _, idx = cKDTree(n).query(m)
        delta = np.abs(m - n[idx])
        keep = ((delta[:, 0] < SPATIAL_TOLERANCE)
                & (delta[:, 1] < SPATIAL_TOLERANCE)
                & (delta[:, 2] < TIME_TOLERANCE))
        if keep.any():
            matched_mod.append(dm.iloc[keep])
            matched_viirs.append(dn.iloc[idx[keep]])
    return tuple(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                 for parts in (matched_mod, matched_viirs))


def initialize_worker(modis_path: Path, ocean_only: bool) -> None:
    """Load the MODIS input once per worker, including on spawn platforms."""
    global _MODIS, _OCEAN_ONLY
    _MODIS = load_modis(modis_path)
    _OCEAN_ONLY = ocean_only


def process_file(path: Path) -> tuple:
    """Process one VIIRS file; propagate errors with the input filename."""
    try:
        return collocate(filter_viirs(path, _OCEAN_ONLY), _MODIS)
    except Exception as exc:
        raise RuntimeError(f'Failed to process {path}: {exc}') from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, required=True)
    parser.add_argument('--modis-file', type=Path, required=True)
    parser.add_argument('--viirs-dir', type=Path, required=True,
                        help='Directory containing only the intended year/season inputs')
    parser.add_argument('--viirs-pattern', default='**/*.mat')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--ocean-only', action='store_true',
                        help='Apply the ocean mask; default only records the flag (legacy behaviour)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    if args.workers < 1:
        parser.error('--workers must be positive')
    files = sorted(p for p in args.viirs_dir.glob(args.viirs_pattern) if p.is_file())
    if not files:
        parser.error('No VIIRS files found')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.info('Year=%s; files=%s; workers=%s; ocean_only=%s',
                 args.year, len(files), args.workers, args.ocean_only)
    mod_parts, viirs_parts = [], []
    init_args = (args.modis_file, args.ocean_only)
    def collect(results):
        for mod, viirs in tqdm(results, total=len(files), unit='file'):
            if not mod.empty:
                mod_parts.append(mod)
                viirs_parts.append(viirs)
    if args.workers == 1:
        initialize_worker(*init_args)
        collect(map(process_file, files))
    else:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=initialize_worker, initargs=init_args) as pool:
            collect(pool.map(process_file, files))
    if not mod_parts:
        raise RuntimeError('No matched observations; no output written')
    mod = pd.concat(mod_parts, ignore_index=True)
    viirs = pd.concat(viirs_parts, ignore_index=True)
    if len(mod) != len(viirs):
        raise RuntimeError('Paired output lengths differ')
    mod.to_csv(args.output_dir / f'MODIS_matched_all_{args.year}.csv', index=False)
    viirs.to_csv(args.output_dir / f'NPP_matched_all_{args.year}.csv', index=False)
    logging.info('Saved %s paired observations to %s', len(mod), args.output_dir)


if __name__ == '__main__':
    main()
