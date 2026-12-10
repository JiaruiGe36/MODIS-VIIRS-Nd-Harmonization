#!/usr/bin/env python3
"""Train the MLP used for MODIS–VIIRS Nd harmonization.

Inputs: paired MODIS and NPP CSV files, with identical row ordering.
Outputs: model state dictionary, fitted scalers, training metrics and configuration.
The default years exclude 2017 for independent evaluation.
Optional evaluation produces four density panels and physical-unit metrics.
The script preserves the original batch-normalized cosine-weighted loss and
sample-count-weighted epoch aggregation. RMSE and R2 are unweighted and
computed after inverse transformation of the target.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

FEATURES = ['nd21_90', 'satZ', 'solZ', 'lat', 'lon', 'tau90', 're21_90']
DEFAULT_YEARS = [2012, 2013, 2014, 2015, 2016, 2018]


class TabularDataset(Dataset):
    """Store standardized predictors, targets and original latitude."""

    def __init__(self, x, y, lat):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.lat = torch.tensor(lat, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.lat[idx]


class MLP(nn.Module):
    """Fully connected regression network with three hidden layers."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def loss_weight(pred, target, lat_deg):
    """Return batch-normalized cosine-latitude-weighted MSE."""
    weights = torch.clamp(torch.cos(torch.deg2rad(lat_deg.flatten())), min=1e-3)
    squared_error = (pred.flatten() - target.flatten()).square()
    return (weights * squared_error).sum() / weights.sum()


def load_pairs(data_dir, years, late_data_dir=None):
    """Load paired annual files without changing their row order."""
    modis, viirs, sources = [], [], []
    for year in years:
        root = late_data_dir if year in (2020, 2021) and late_data_dir else data_dir
        candidates = ['matched_all', 'matched'] if year in (2020, 2021) else ['matched', 'matched_all']
        for stem in candidates:
            mp = root / f'MODIS_{stem}_{year}.csv'
            vp = root / f'NPP_{stem}_{year}.csv'
            if mp.is_file() and vp.is_file():
                break
        else:
            raise FileNotFoundError(f'No complete CSV pair for {year} in {root}')
        print(f'Loading {year}: {mp} | {vp}')
        m, v = pd.read_csv(mp), pd.read_csv(vp)
        if len(m) != len(v):
            raise ValueError(f'Row count mismatch in {year}: {len(m)} vs {len(v)}')
        modis.append(m)
        viirs.append(v)
        sources.append({'year': year, 'modis': str(mp), 'viirs': str(vp)})
    m, v = pd.concat(modis, ignore_index=True), pd.concat(viirs, ignore_index=True)
    mask = (~m[FEATURES].isna().any(axis=1) & ~v['nd21_90'].isna()
            & (m['ocean_mask'] == True) & (v['ocean_mask'] == True))
    print(f'Valid paired samples: {mask.sum()} / {len(mask)}')
    x = m.loc[mask, FEATURES].to_numpy(dtype=np.float32)
    y = v.loc[mask, 'nd21_90'].to_numpy(dtype=np.float32).reshape(-1, 1)
    lat = m.loc[mask, 'lat'].to_numpy(dtype=np.float32)
    if len(x) < 6 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Insufficient samples or non-finite values after filtering.')
    return x, y, lat, sources


def run_one_loader(model, loader, optimizer, device, y_scaler, training=False):
    """Run one epoch and report loss, physical-unit RMSE and R2."""
    model.train(training)
    loss_sum, n_samples = 0.0, 0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for xb, yb, latb in loader:
            xb, yb, latb = xb.to(device), yb.to(device), latb.to(device)
            pred = model(xb)
            loss = loss_weight(pred, yb, latb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            bs = xb.size(0)
            loss_sum += loss.item() * bs
            n_samples += bs
            targets.append(yb.detach().cpu().numpy())
            predictions.append(pred.detach().cpu().numpy())
    true = y_scaler.inverse_transform(np.concatenate(targets))
    pred = y_scaler.inverse_transform(np.concatenate(predictions))
    return loss_sum / n_samples, float(np.sqrt(mean_squared_error(true, pred))), float(r2_score(true, pred))


def evaluate_model(model, datasets, x_scaler, y_scaler, device, args):
    """Evaluate the selected checkpoint and save four density panels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    root = args.test_data_dir or args.late_data_dir or args.data_dir
    for stem in ('matched_all', 'matched'):
        mp = root / f'MODIS_{stem}_2017.csv'
        vp = root / f'NPP_{stem}_2017.csv'
        if mp.is_file() and vp.is_file():
            break
    else:
        raise FileNotFoundError(f'No complete 2017 test pair in {root}')
    m, v = pd.read_csv(mp), pd.read_csv(vp)
    if len(m) != len(v):
        raise ValueError('2017 paired files have different row counts.')
    mask = (~m[FEATURES].isna().any(axis=1) & ~v['nd21_90'].isna()
            & (m['ocean_mask'] == True) & (v['ocean_mask'] == True))
    day = pd.to_numeric(m['Day'], errors='raise')
    if not (day[mask].between(1, 365) & (day[mask] % 1 == 0)).all():
        raise ValueError('2017 Day must contain valid integer day-of-year values.')
    month = (pd.Timestamp('2017-01-01') + pd.to_timedelta(day.where(mask) - 1, unit='D')).dt.month
    for name, title, keep in [
        ('test_2017', 'Test Set (2017)', mask),
        ('test_2017_filtered', 'Test Set (2017 No 3/6/9/12)', mask & ~month.isin([3, 6, 9, 12])),
    ]:
        x = m.loc[keep, FEATURES].to_numpy(dtype=np.float32)
        y = v.loc[keep, 'nd21_90'].to_numpy(dtype=np.float32).reshape(-1, 1)
        if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Insufficient or non-finite samples in {name}.')
        datasets.append((name, title, x_scaler.transform(x), y_scaler.transform(y)))

    results = []
    model.eval()
    for name, title, x, y in datasets:
        loader = DataLoader(torch.utils.data.TensorDataset(
            torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)),
            batch_size=args.batch_size, shuffle=False)
        targets, predictions = [], []
        with torch.no_grad():
            for xb, yb in loader:
                targets.append(yb.numpy())
                predictions.append(model(xb.to(device)).cpu().numpy())
        true = y_scaler.inverse_transform(np.concatenate(targets)).ravel()
        pred = y_scaler.inverse_transform(np.concatenate(predictions)).ravel()
        if not np.isfinite(pred).all():
            raise ValueError(f'Non-finite predictions in {name}.')
        results.append((name, title, true, pred))

    xymax = 1.05 * max(max(t.max(), p.max()) for _, _, t, p in results)
    if xymax <= 0:
        raise ValueError('Cannot construct a positive plotting range.')
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    metrics = []
    for ax, (name, title, true, pred) in zip(axes, results):
        rmse = float(np.sqrt(mean_squared_error(true, pred)))
        r2 = float(r2_score(true, pred))
        h, xe, ye = np.histogram2d(true, pred, bins=102,
                                   range=[[0, xymax], [0, xymax]])
        plotted = int(h.sum())
        h[h < 1] = np.nan
        # Histogram axis 0 is the reference Nd; transpose for pcolormesh.
        im = ax.pcolormesh(xe, ye, np.log10(h.T), cmap='nipy_spectral',
                           vmin=0, vmax=5, shading='flat', zorder=10)
        ax.plot([0, xymax], [0, xymax], 'r--', lw=1.5, zorder=20)
        ax.set(xlim=(0, xymax), ylim=(0, xymax), aspect='equal',
               xlabel='VIIRS Nd (cm$^{-3}$)', ylabel='Predicted Nd (cm$^{-3}$)')
        ax.set_title(f'{title}\n$R^2={r2:.2f}$  RMSE={rmse:.2f}', fontsize=12)
        ax.text(0.03, 0.85, f'$N={len(true):,}$', transform=ax.transAxes, fontsize=11)
        ax.grid(zorder=-10)
        metrics.append(dict(dataset=name, n_samples=len(true), rmse=rmse, r2=r2,
                            n_plotted=plotted, n_outside_plot=len(true)-plotted))
        print(f'{name}: N={len(true):,}, RMSE={rmse:.4f}, R2={r2:.4f}')
    fig.subplots_adjust(wspace=0.35, right=0.88)
    cbar = fig.colorbar(im, ax=axes, pad=0.03, fraction=0.025, shrink=0.85)
    cbar.set_label('Counts (log10)', fontsize=13)
    cbar.set_ticks(range(6))
    cbar.set_ticklabels([r'$10^{%d}$' % t for t in range(6)])
    fig.savefig(args.output_dir / 'four_dataset_eval_mlp_7feat.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(metrics).to_csv(args.output_dir / 'evaluation_metrics.csv', index=False)
    (args.output_dir / 'evaluation_config.json').write_text(json.dumps({
        'test_year': 2017, 'modis_file': str(mp), 'viirs_file': str(vp),
        'excluded_months': [3, 6, 9, 12], 'histogram_bins': 102,
        'metrics_include_all_valid_samples': True}, indent=2) + '\n', encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--late-data-dir', type=Path)
    parser.add_argument('--test-data-dir', type=Path, help='Directory containing paired 2017 CSV files.')
    parser.add_argument('--skip-evaluation', action='store_true', help='Train without independent evaluation.')
    parser.add_argument('--output-dir', type=Path, default=Path('lib'))
    parser.add_argument('--years', type=int, nargs='+', default=DEFAULT_YEARS)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--epochs', type=int, default=20000)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0, cuda:7, etc.')
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.batch_size, args.epochs, args.patience) < 1 or args.lr <= 0:
        raise ValueError('Training hyperparameters must be positive.')
    if len(set(args.years)) != len(args.years):
        raise ValueError('Duplicate training years are not allowed.')
    if 2017 in args.years and not args.skip_evaluation:
        raise ValueError('2017 must be excluded from training for independent evaluation.')
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x, y, lat, sources = load_pairs(args.data_dir, args.years, args.late_data_dir)
    x_train, x_val, y_train, y_val, lat_train, lat_val = train_test_split(
        x, y, lat, test_size=0.2, random_state=args.seed)
    x_scaler, y_scaler = StandardScaler(), StandardScaler()
    x_train = x_scaler.fit_transform(x_train)
    x_val = x_scaler.transform(x_val)
    y_train_std = y_scaler.fit_transform(y_train)
    y_val_std = y_scaler.transform(y_val)
    train_loader = DataLoader(TabularDataset(x_train, y_train_std, lat_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TabularDataset(x_val, y_val_std, lat_val), batch_size=args.batch_size, shuffle=False)
    model = MLP(len(FEATURES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss, best_state, best_epoch, counter = np.inf, None, None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        tr = run_one_loader(model, train_loader, optimizer, device, y_scaler, True)
        va = run_one_loader(model, val_loader, optimizer, device, y_scaler)
        print(f'Epoch {epoch:04d} | Train Loss {tr[0]:.4f} RMSE {tr[1]:.4f} R2 {tr[2]:.4f} | Val Loss {va[0]:.4f} RMSE {va[1]:.4f} R2 {va[2]:.4f}')
        history.append(dict(zip(['epoch', 'train_loss', 'train_rmse', 'train_r2', 'val_loss', 'val_rmse', 'val_r2'], [epoch, *tr, *va])))
        if va[0] < best_loss:
            best_loss, best_epoch, counter = va[0], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
            if counter >= args.patience:
                print(f'Early stopping at epoch {epoch}.')
                break
    if best_state is None:
        raise RuntimeError('No valid model checkpoint was obtained.')
    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, args.output_dir / 'best_model.pth')
    joblib.dump(x_scaler, args.output_dir / 'x_scaler.save')
    joblib.dump(y_scaler, args.output_dir / 'y_scaler.save')
    pd.DataFrame(history).to_csv(args.output_dir / 'train_metrics.csv', index=False)
    config = vars(args).copy()
    config.update(features=FEATURES, hidden_layers=[256, 128, 64], validation_fraction=0.2,
                  best_epoch=best_epoch, best_val_loss=best_loss, resolved_device=str(device),
                  training_samples=len(x_train), validation_samples=len(x_val), sources=sources,
                  torch_version=str(torch.__version__))
    (args.output_dir / 'training_config.json').write_text(json.dumps(config, indent=2, default=str) + '\n', encoding='utf-8')
    print(f'Training complete. Best validation loss: {best_loss:.4f}. Outputs: {args.output_dir}')
    if not args.skip_evaluation:
        evaluate_model(model, [
            ('training', 'Training Set', x_train, y_train_std),
            ('validation', 'Validation Set', x_val, y_val_std),
        ], x_scaler, y_scaler, device, args)


if __name__ == '__main__':
    main()
