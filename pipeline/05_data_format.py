#!/usr/bin/env python3
"""Convert annual ocean-only harmonized MODIS Nd CSV files to NetCDF4.

Input Time must be integer UTC HHMM and Day must be one-based day of year.
The input must already be ocean-filtered. No spatial aggregation or Nd scaling
is performed. The output contains individual observations, not a regular grid.
"""
import argparse
import calendar
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

COLUMNS = ['predicted_nd', 'lat', 'lon', 'Year', 'Day', 'Time']


def convert_year(source, destination, year):
    """Validate observations and write one annual NetCDF file."""
    df = pd.read_csv(source, usecols=COLUMNS)
    for name in COLUMNS:
        df[name] = pd.to_numeric(df[name], errors='raise')
    before = len(df)
    df = df.loc[np.isfinite(df.predicted_nd) & (df.predicted_nd >= 0)].copy()
    print(f'{year}: removed {before-len(df)} negative or non-finite Nd values; kept {len(df)} observations.')
    if df.empty:
        raise ValueError(f'{source}: no valid observations')
    if not np.isfinite(df[COLUMNS].to_numpy()).all():
        raise ValueError(f'{source}: non-finite coordinates or date fields')
    for name in ('Year', 'Day', 'Time'):
        if not (df[name] == np.floor(df[name])).all():
            raise ValueError(f'{source}: {name} must contain integers')
    if not (df.Year == year).all():
        raise ValueError(f'{source}: Year does not match filename')
    if not df.Day.between(1, 365 + calendar.isleap(year)).all():
        raise ValueError(f'{source}: invalid day of year')
    hhmm = df.Time.to_numpy(dtype=np.int64)
    if not ((hhmm >= 0) & (hhmm // 100 < 24) & (hhmm % 100 < 60)).all():
        raise ValueError(f'{source}: invalid UTC HHMM')
    if not df.lat.between(-90, 90).all() or not df.lon.between(-180, 360).all():
        raise ValueError(f'{source}: invalid geographic coordinates')
    lon = ((df.lon.to_numpy() + 180) % 360) - 180
    minutes = (df.Day.to_numpy(dtype=np.int64)-1)*1440 + hhmm//100*60 + hhmm%100
    time = np.datetime64(f'{year}-01-01T00:00') + minutes.astype('timedelta64[m]')
    ds = xr.Dataset(
        data_vars={
            'Harmonized_nd': ('obs', df.predicted_nd.to_numpy(dtype=np.float32), {
                'long_name': 'Harmonized cloud droplet number concentration',
                'units': 'cm-3', 'valid_min': np.float32(0)}),
            'Year': ('obs', df.Year.to_numpy(dtype=np.int16), {'long_name': 'Calendar year'}),
            'Day': ('obs', df.Day.to_numpy(dtype=np.int16), {'long_name': 'Day of year', 'valid_min': np.int16(1), 'valid_max': np.int16(365 + calendar.isleap(year))}),
            'Time': ('obs', hhmm.astype(np.int16), {'long_name': 'Observation time (UTC, HHMM)', 'comment': 'Integer HHMM; format with four digits for display.', 'units': '1', 'valid_min': np.int16(0), 'valid_max': np.int16(2359)}),
        },
        coords={
            'obs': ('obs', np.arange(len(df), dtype=np.int64)),
            'lat': ('obs', df.lat.to_numpy(dtype=np.float32), {'standard_name': 'latitude', 'units': 'degrees_north', 'valid_min': np.float32(-90), 'valid_max': np.float32(90)}),
            'lon': ('obs', lon.astype(np.float32), {'standard_name': 'longitude', 'units': 'degrees_east', 'valid_min': np.float32(-180), 'valid_max': np.float32(180)}),
            'time': ('obs', time, {'standard_name': 'time', 'long_name': 'Observation time (UTC)'}),
        },
        attrs={'title': f'Harmonized MODIS-VIIRS Nd {year}',
               'summary': 'Harmonized cloud droplet number concentration derived from MODIS using a VIIRS-consistent machine learning model.',
               'source': 'MODIS observations with machine learning harmonization',
               'history': f'Created on {datetime.now(timezone.utc).isoformat()}',
               'Conventions': 'CF-1.8', 'featureType': 'point'})
    encoding = {name: {'zlib': True, 'complevel': 4, '_FillValue': None} for name in ds.variables}
    encoding['time'].update({'units': f'minutes since {year}-01-01 00:00:00', 'calendar': 'proleptic_gregorian', 'dtype': 'int64'})
    ds.to_netcdf(destination, engine='netcdf4', format='NETCDF4', encoding=encoding)
    ds.close()
    print(f'Saved: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True, help='Ocean-only annual CSV directory')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--start-year', type=int, default=2003)
    parser.add_argument('--end-year', type=int, default=2018)
    parser.add_argument('--skip-missing', action='store_true')
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error('start-year must not exceed end-year')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for year in range(args.start_year, args.end_year + 1):
        source = args.input_dir / f'Model_{year}.csv'
        if not source.is_file():
            if args.skip_missing:
                print(f'Skipping missing file: {source}')
                continue
            raise FileNotFoundError(source)
        convert_year(source, args.output_dir / f'Harmonized_nd_{year}.nc', year)
        count += 1
    if not count:
        raise RuntimeError('No annual files converted')
    print(f'Done: {count} annual files converted.')


if __name__ == '__main__':
    main()
