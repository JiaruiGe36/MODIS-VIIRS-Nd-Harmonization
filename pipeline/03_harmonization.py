#!/usr/bin/env python3
"""Apply the trained MODIS–VIIRS Nd harmonization model to annual MODIS CSVs.

Inputs: MODIS_Filtered_<year>.csv and trusted model/scaler artifacts from
02_model_training.py. Outputs: Model_<year>.csv, retaining valid input rows
in their original order. The default period is 2003–2018 (dataset v4).
This stage does not process the VIIRS continuation or perform ocean gridding.
"""

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

FEATURES = ['nd21_90', 'satZ', 'solZ', 'lat', 'lon', 'tau90', 're21_90']
EXTRA_COLUMNS = ['Year', 'Day', 'Time', 'satZ', 'solZ', 'tau90', 're21_90', 'nd21_90']
OUTPUT_COLUMNS = ['predicted_nd', 'lat', 'lon', *EXTRA_COLUMNS]
REPO_ROOT = Path(__file__).resolve().parent.parent


class MLP(nn.Module):
    """Network architecture identical to the training model."""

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


class InferenceDataset(Dataset):
    """Store standardized predictors for ordered batch inference."""

    def __init__(self, x):
        self.x = torch.tensor(x, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx]


def predict(model, loader, device):
    """Return standardized predictions in input row order."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for xb in loader:
            predictions.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(predictions, axis=0) if predictions else np.empty((0, 1), dtype=np.float32)


def load_artifacts(model_dir, device):
    """Load trusted weights and fitted scalers; never refit on inference data."""
    model = MLP(len(FEATURES)).to(device)
    model.load_state_dict(torch.load(model_dir / 'best_model.pth', map_location=device, weights_only=True))
    model.eval()
    x_scaler = joblib.load(model_dir / 'x_scaler.save')
    y_scaler = joblib.load(model_dir / 'y_scaler.save')
    if x_scaler.n_features_in_ != len(FEATURES) or y_scaler.n_features_in_ != 1:
        raise ValueError('Scaler dimensions do not match the model architecture.')
    if hasattr(x_scaler, 'feature_names_in_') and list(x_scaler.feature_names_in_) != FEATURES:
        raise ValueError('Input scaler feature order does not match FEATURES.')
    return model, x_scaler, y_scaler


def harmonize_year(year, args, model, x_scaler, y_scaler, device):
    """Apply the historical inference procedure and write one annual CSV."""
    source = args.data_dir / f'MODIS_Filtered_{year}.csv'
    df = pd.read_csv(source)
    required = set(FEATURES + EXTRA_COLUMNS)
    if args.ocean_only:
        required.add('ocean_mask')
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f'{source}: missing columns {sorted(missing)}')
    logging.info('%s: %d input rows', year, len(df))
    if args.ocean_only:
        df = df.loc[df['ocean_mask'].isin([True, 1])].copy()
    # Use MODIS Nd directly, without an additional multiplicative adjustment.
    x = df[FEATURES].to_numpy(dtype=np.float32)
    mask = ~np.isnan(x).any(axis=1)
    x_clean = x[mask]
    logging.info('%s: %d valid rows; %d rows removed for NaN predictors', year, len(x_clean), int((~mask).sum()))
    if not len(x_clean):
        logging.warning('%s: no valid samples; no output written', year)
        return False
    if not np.isfinite(x_clean).all():
        raise ValueError(f'{source}: infinite predictor values found')
    x_test = x_scaler.transform(x_clean)
    loader = DataLoader(InferenceDataset(x_test), batch_size=args.batch_size, shuffle=False)
    predicted_nd = y_scaler.inverse_transform(predict(model, loader, device)).ravel()
    # Preserve the original output schema and original MODIS Nd values.
    result = pd.DataFrame({'predicted_nd': predicted_nd,
                           'lat': df['lat'].to_numpy()[mask],
                           'lon': df['lon'].to_numpy()[mask]})
    extra = pd.DataFrame(df[EXTRA_COLUMNS].to_numpy()[mask], columns=EXTRA_COLUMNS)
    result = pd.concat([result, extra], axis=1)
    destination = args.output_dir / f'Model_{year}.csv'
    result.to_csv(destination, index=False, columns=OUTPUT_COLUMNS)
    logging.info('%s: saved %d rows to %s', year, len(result), destination)
    return True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=REPO_ROOT / 'lib')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--start-year', type=int, default=2003)
    parser.add_argument('--end-year', type=int, default=2018)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--ocean-only', action='store_true', help='Apply the input ocean mask (off in the original inference).')
    parser.add_argument('--skip-missing', action='store_true', help='Allow missing annual input files.')
    args = parser.parse_args()
    if args.start_year > args.end_year or args.batch_size < 1:
        parser.error('Invalid year range or batch size.')
    return args


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = parse_args()
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    years = range(args.start_year, args.end_year + 1)
    missing = [year for year in years if not (args.data_dir / f'MODIS_Filtered_{year}.csv').is_file()]
    if missing and not args.skip_missing:
        raise FileNotFoundError(f'Missing annual MODIS inputs: {missing}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, x_scaler, y_scaler = load_artifacts(args.model_dir, device)
    logging.info('Device: %s; ocean-only: %s', device, args.ocean_only)
    completed = []
    for year in years:
        if year in missing:
            logging.warning('%s: missing input; skipped', year)
            continue
        if harmonize_year(year, args, model, x_scaler, y_scaler, device):
            completed.append(year)
    logging.info('Completed years: %s; years without new output: %s', completed, sorted(set(years) - set(completed)))
    if len(completed) != len(years) and not args.skip_missing:
        raise RuntimeError('Not all requested years produced output.')


if __name__ == '__main__':
    main()
