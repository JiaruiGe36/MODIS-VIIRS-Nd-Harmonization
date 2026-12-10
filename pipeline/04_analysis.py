#!/usr/bin/env python3
"""Analyze collocated MODIS, VIIRS and harmonized Nd observations.

Produce 2017 spatial comparisons on a one-degree grid and sample-based
cosine-latitude-weighted annual means for 2012–2018. Inputs must be paired
CSV files with identical row ordering. No multiplicative Nd adjustment is
applied. Annual predictions are regenerated from the trained model to ensure
that all three series use the same paired samples.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES = ['nd21_90', 'satZ', 'solZ', 'lat', 'lon', 'tau90', 're21_90']


class MLP(nn.Module):
    """Network architecture identical to the training script."""
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


def load_pairs(root, year, prefer_all=False):
    """Read one annual pair and apply the training-stage validity mask."""
    stems = ('matched_all', 'matched') if prefer_all else ('matched', 'matched_all')
    for stem in stems:
        mp = root / f'MODIS_{stem}_{year}.csv'
        vp = root / f'NPP_{stem}_{year}.csv'
        if mp.is_file() and vp.is_file():
            break
    else:
        raise FileNotFoundError(f'No complete pair for {year} in {root}')
    print(f'{year}: {mp} | {vp}')
    m = pd.read_csv(mp)
    v = pd.read_csv(vp)
    if len(m) != len(v):
        raise ValueError(f'Unequal paired row counts for {year}')
    x = m[FEATURES].to_numpy(dtype=np.float32)
    y = v['nd21_90'].to_numpy(dtype=np.float32)
    mask = (~np.isnan(x).any(axis=1) & ~np.isnan(y)
            & m['ocean_mask'].isin([True, 1]).to_numpy()
            & v['ocean_mask'].isin([True, 1]).to_numpy())
    m, v = m.loc[mask].reset_index(drop=True), v.loc[mask].reset_index(drop=True)
    if m.empty:
        raise ValueError(f'No valid paired samples for {year}')
    if not np.isfinite(x[mask]).all() or not np.isfinite(y[mask]).all():
        raise ValueError(f'Non-finite predictors or targets for {year}')
    return m, v


def predict(model, x_scaler, y_scaler, frame, device, batch_size):
    """Predict Nd in physical units while preserving sample order."""
    x = x_scaler.transform(frame[FEATURES].to_numpy(dtype=np.float32))
    loader = DataLoader(TensorDataset(torch.as_tensor(x, dtype=torch.float32)),
                        batch_size=batch_size, shuffle=False)
    model.eval()
    with torch.inference_mode():
        parts = [model(batch.to(device)).cpu().numpy() for (batch,) in loader]
    result = y_scaler.inverse_transform(np.concatenate(parts)).ravel()
    if not np.isfinite(result).all():
        raise ValueError('Non-finite model predictions')
    return result


def create_grid_data(lats, lons, nd, lon_edges, lat_edges):
    """Compute within-cell cosine-latitude-weighted sample means."""
    weights = np.cos(np.radians(lats))
    total = np.histogram2d(lats, lons, bins=[lat_edges, lon_edges],
                           weights=nd * weights)[0]
    count = np.histogram2d(lats, lons, bins=[lat_edges, lon_edges],
                           weights=weights)[0]
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count != 0)


def spatial_analysis(m, v, pred, output):
    """Map the independent test pair on MODIS coordinates, as in the source."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    lat = m['lat'].to_numpy(dtype=np.float32)
    lon = m['lon'].to_numpy(dtype=np.float32)
    lon_edges = np.arange(-180, 181, 1)
    lat_edges = np.arange(-90, 91, 1)
    lon = (lon + 180) % 360 - 180
    grids = [create_grid_data(lat, lon, values, lon_edges, lat_edges)
             for values in (v['nd21_90'].to_numpy(dtype=np.float32), pred,
                            m['nd21_90'].to_numpy(dtype=np.float32))]
    viirs, harmonized, modis = grids
    diff = harmonized - viirs
    pct = np.divide(100 * diff, viirs + 1e-8,
                    out=np.full_like(diff, np.nan), where=np.isfinite(viirs) & (viirs != 0))
    np.savez_compressed(output / 'Nd_2017_grids.npz', lat_edges=lat_edges,
                        lon_edges=lon_edges, viirs_nd=viirs, harmonized_nd=harmonized,
                        modis_nd=modis, difference=diff, percentage_difference=pct)
    fig = plt.figure(figsize=(15, 10))
    titles = ['(a) 2017 VIIRS Nd', '(b) 2017 Harmonized Nd',
              '(c) 2017 MODIS Nd', '(d) Percentage Difference']
    meshes = []
    for i, (grid, title) in enumerate(zip(grids + [pct], titles)):
        ax = fig.add_subplot(2, 2, i + 1, projection=ccrs.Robinson())
        if i < 3:
            data = np.full_like(grid, np.nan)
            np.log(grid, out=data, where=grid > 0)
            cmap, vmin, vmax = 'jet', np.log(10), np.log(500)
        else:
            data, cmap, vmin, vmax = grid, 'RdBu_r', -50, 50
        meshes.append(ax.pcolormesh(lon_edges, lat_edges, data, shading='flat',
                                    cmap=cmap, vmin=vmin, vmax=vmax,
                                    transform=ccrs.PlateCarree()))
        ax.set_global()
        ax.set_title(title, fontsize=25, pad=12)
        ax.coastlines(resolution='110m', color='k', linewidth=0.8)
        ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3, zorder=0)
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray',
                          alpha=0.5, linestyle='--')
        gl.top_labels = gl.right_labels = False
        gl.left_labels = gl.bottom_labels = True
        gl.xlabel_style, gl.ylabel_style = {'size': 15}, {'size': 16}
    fig.subplots_adjust(left=0.07, right=0.93, top=0.92, bottom=0.12,
                        wspace=0.12, hspace=0.25)
    cb = fig.colorbar(meshes[0], cax=fig.add_axes([0.08, 0.05, 0.40, 0.015]),
                      orientation='horizontal')
    ticks = [10, 100, 200, 350, 500]
    cb.set_ticks(np.log(ticks), labels=[str(t) for t in ticks])
    cb.set_label(r'Nd climatology (cm$^{-3}$)', fontsize=20)
    cb = fig.colorbar(meshes[-1], cax=fig.add_axes([0.52, 0.05, 0.40, 0.015]),
                      orientation='horizontal')
    cb.set_label('Difference (%)', fontsize=20)
    fig.savefig(output / 'Nd_2x2_comparison_2017.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def weighted_mean(nd, lat):
    """Sample-based cosine-weighted mean, not an equal-area grid mean."""
    nd, lat = np.asarray(nd, dtype=np.float32), np.asarray(lat, dtype=np.float32)
    if not np.isfinite(nd).all() or not np.isfinite(lat).all() or np.any(abs(lat) > 90):
        raise ValueError('Invalid Nd or latitude in annual mean')
    weights = np.cos(np.radians(lat))
    if weights.sum() <= 0:
        raise ValueError('Non-positive total latitude weight')
    return float(np.sum(nd * weights) / np.sum(weights))


def annual_analysis(rows, output):
    """Save annual statistics and the three-series comparison figure."""
    df = pd.DataFrame(rows)
    df.to_csv(output / 'annual_mean_nd_2012_2018.csv', index=False)
    fig, ax = plt.subplots(figsize=(4, 6))
    for col, label, marker, color, style in [
        ('modis_mean_nd', 'MODIS', 'o', '#1f77b4', '-'),
        ('viirs_mean_nd', 'VIIRS', 's', '#ff7f0e', '-'),
        ('harmonized_mean_nd', 'MLP Prediction', '^', '#2ca02c', '--')]:
        ax.plot(df.year, df[col], marker=marker, linewidth=2, markersize=6,
                label=label, color=color, linestyle=style)
    ax.set(xlabel='Year', ylabel=r'Mean Nd (cm$^{-3}$)',
           title='Global Nd Comparison (2012–2018)')
    ax.set_xticks(df.year)
    ax.tick_params(axis='x', rotation=45)
    ax.set_ylim(bottom=50)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    fig.tight_layout()
    fig.savefig(output / 'annual_mean_nd_2012_2018.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--test-data-dir', type=Path, help='2017 spatial-test pair directory')
    parser.add_argument('--model-dir', type=Path, default=Path('lib'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    model = MLP(len(FEATURES)).to(device)
    model.load_state_dict(torch.load(args.model_dir / 'best_model.pth',
                                     map_location=device, weights_only=True))
    xs = joblib.load(args.model_dir / 'x_scaler.save')
    ys = joblib.load(args.model_dir / 'y_scaler.save')
    if xs.n_features_in_ != len(FEATURES) or ys.n_features_in_ != 1:
        raise ValueError('Scaler dimensions do not match the model')
    m, v = load_pairs(args.test_data_dir or args.data_dir, 2017, prefer_all=True)
    pred = predict(model, xs, ys, m, device, args.batch_size)
    spatial_analysis(m, v, pred, args.output_dir)
    del m, v, pred
    rows = []
    for year in range(2012, 2019):
        # Annual series uses the original annual-pair directory, including 2017.
        m, v = load_pairs(args.data_dir, year)
        pred = predict(model, xs, ys, m, device, args.batch_size)
        rows.append(dict(year=year, n_samples=len(m),
                         modis_mean_nd=weighted_mean(m.nd21_90, m.lat),
                         viirs_mean_nd=weighted_mean(v.nd21_90, v.lat),
                         harmonized_mean_nd=weighted_mean(pred, m.lat)))
    annual_analysis(rows, args.output_dir)
    print(f'Analysis complete: {args.output_dir}')


if __name__ == '__main__':
    main()
