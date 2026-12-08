import argparse
import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_ETT_minute
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast


def get_sequential_loader(args, flag):
    timeenc = 0 if args.embed != 'timeF' else 1
    data_set = Dataset_ETT_minute(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
    )
    data_loader = DataLoader(
        data_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    return data_set, data_loader


def collect_predictions(exp, args, flag):
    data_set, data_loader = get_sequential_loader(args, flag)
    preds_model = []
    preds_seasonal = []
    trues = []

    exp.model.eval()
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in data_loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            batch_x_mark = batch_x_mark.float().to(exp.device)
            batch_y_mark = batch_y_mark.float().to(exp.device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat(
                [batch_y[:, :args.label_len, :], dec_inp], dim=1
            ).float().to(exp.device)

            if args.output_attention:
                outputs = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            f_dim = -1 if args.features == 'MS' else 0
            pred_m = outputs[:, -args.pred_len:, f_dim:].detach().cpu().numpy()[0]
            true_y = batch_y[:, -args.pred_len:, f_dim:].detach().cpu().numpy()[0]
            # Pola harian: mengulang pred_len (96) pengamatan terakhir dari input
            pred_s = batch_x[:, -args.pred_len:, f_dim:].detach().cpu().numpy()[0]

            preds_model.append(pred_m)
            preds_seasonal.append(pred_s)
            trues.append(true_y)

    preds_model = np.asarray(preds_model, dtype=np.float32)
    preds_seasonal = np.asarray(preds_seasonal, dtype=np.float32)
    trues = np.asarray(trues, dtype=np.float32)
    return data_set, preds_model, preds_seasonal, trues


def compute_mae_mse(pred, true):
    diff = pred - true
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    return mae, mse


def find_best_fixed_weight(preds_model, preds_seasonal, trues):
    best_w = 0.5
    best_mae = float('inf')
    for w in np.linspace(0.0, 1.0, 21):
        comb = w * preds_model + (1.0 - w) * preds_seasonal
        mae, _ = compute_mae_mse(comb, trues)
        if mae < best_mae:
            best_mae = mae
            best_w = float(round(w, 4))
    return best_w, best_mae


def run_adaptive_ensemble(preds_model, preds_seasonal, trues, pred_len=96, history_len=24, w_fixed=0.5, eps=1e-8):
    n = len(trues)
    preds_adaptive = np.empty_like(preds_model)
    weights = np.empty(n, dtype=np.float32)
    e_models = np.full(n, np.nan, dtype=np.float32)
    e_seasonals = np.full(n, np.nan, dtype=np.float32)

    abs_err_model = np.abs(preds_model - trues)
    abs_err_seasonal = np.abs(preds_seasonal - trues)

    for i in range(n):
        last_completed = i - pred_len
        if last_completed < history_len - 1:
            w = w_fixed
        else:
            start_k = last_completed - history_len + 1
            e_m = float(np.median(abs_err_model[start_k:last_completed + 1]))
            e_s = float(np.median(abs_err_seasonal[start_k:last_completed + 1]))
            w = e_s / (e_m + e_s + eps)
            e_models[i] = e_m
            e_seasonals[i] = e_s

        weights[i] = w
        preds_adaptive[i] = w * preds_model[i] + (1.0 - w) * preds_seasonal[i]

    return preds_adaptive, weights, e_models, e_seasonals


def get_split_dates(args, flag):
    df_raw = pd.read_csv(os.path.join(args.root_path, args.data_path))
    type_map = {'train': 0, 'val': 1, 'test': 2}
    set_type = type_map[flag]
    border1s = [
        0,
        12 * 30 * 24 * 4 - args.seq_len,
        12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - args.seq_len,
    ]
    border1 = border1s[set_type]
    return df_raw['date'].values, border1


def find_audit_and_helpful_examples(
    preds_model, preds_seasonal, preds_adaptive, trues,
    weights, e_models, e_seasonals, dates, border1, seq_len, pred_len, history_len
):
    valid_indices = np.where(~np.isnan(e_models))[0]
    if len(valid_indices) == 0:
        return None

    mae_m_per_i = np.mean(np.abs(preds_model - trues), axis=(1, 2))
    mae_s_per_i = np.mean(np.abs(preds_seasonal - trues), axis=(1, 2))
    mae_a_per_i = np.mean(np.abs(preds_adaptive - trues), axis=(1, 2))

    # Cari contoh di mana pola harian membantu (seasonal < model dan adaptive < model)
    helpful = [
        int(idx) for idx in valid_indices
        if mae_s_per_i[idx] < mae_m_per_i[idx] and mae_a_per_i[idx] < mae_m_per_i[idx]
    ]
    chosen_idx = helpful[len(helpful) // 2] if helpful else int(valid_indices[0])

    last_k = chosen_idx - pred_len
    first_k = last_k - history_len + 1

    pred_time_row = border1 + chosen_idx + seq_len - 1
    first_k_pred_row = border1 + first_k + seq_len - 1
    last_k_pred_row = border1 + last_k + seq_len - 1
    last_k_target_avail_row = border1 + last_k + seq_len + pred_len - 1

    return {
        "index": chosen_idx,
        "prediction_time": str(dates[pred_time_row]),
        "history_k_range": [int(first_k), int(last_k)],
        "first_k_prediction_time": str(dates[first_k_pred_row]),
        "last_k_prediction_time": str(dates[last_k_pred_row]),
        "last_k_target_available_time": str(dates[last_k_target_avail_row]),
        "e_model": float(e_models[chosen_idx]),
        "e_musiman": float(e_seasonals[chosen_idx]),
        "weight_w": float(weights[chosen_idx]),
        "sample_mae_itransformer": float(mae_m_per_i[chosen_idx]),
        "sample_mae_pola_harian": float(mae_s_per_i[chosen_idx]),
        "sample_mae_adaptif": float(mae_a_per_i[chosen_idx]),
        "pola_harian_helped": bool(mae_s_per_i[chosen_idx] < mae_m_per_i[chosen_idx]),
    }


def evaluate_split(exp, args, flag, w_fixed, out_dir):
    print(f"\n=== Evaluasi Split: {flag.upper()} ===")
    _, preds_m, preds_s, trues = collect_predictions(exp, args, flag)
    dates, border1 = get_split_dates(args, flag)

    if flag == 'val' and w_fixed is None:
        w_fixed, _ = find_best_fixed_weight(preds_m, preds_s, trues)
        print(f"Bobot tetap terbaik dari validasi: w_fixed = {w_fixed:.4f}")

    preds_fixed = w_fixed * preds_m + (1.0 - w_fixed) * preds_s
    preds_adap, weights, e_models, e_seasonals = run_adaptive_ensemble(
        preds_m, preds_s, trues,
        pred_len=args.pred_len,
        history_len=args.history_len,
        w_fixed=w_fixed,
        eps=args.eps,
    )

    results = {}
    for name, pred in [
        ("iTransformer saja", preds_m),
        ("Pola harian saja", preds_s),
        (f"Gabungan bobot tetap (w={w_fixed:.2f})", preds_fixed),
        ("Gabungan bobot adaptif", preds_adap),
    ]:
        mae, mse = compute_mae_mse(pred, trues)
        results[name] = {"MAE": mae, "MSE": mse}
        print(f"  {name:35s} | MAE: {mae:.6f} | MSE: {mse:.6f}")

    audit = find_audit_and_helpful_examples(
        preds_m, preds_s, preds_adap, trues,
        weights, e_models, e_seasonals,
        dates, border1, args.seq_len, args.pred_len, args.history_len
    )
    if audit:
        print("\n  [Audit Jejak Waktu & Contoh Perhitungan Bobot]")
        for k, v in audit.items():
            print(f"    {k}: {v}")

    np.save(os.path.join(out_dir, f"{flag}_weights_h{args.history_len}.npy"), weights)
    return w_fixed, results, audit


def main():
    parser = argparse.ArgumentParser(description='Evaluasi P02 iTransformer + Pola Harian Adaptif')
    parser.add_argument('--model_id', type=str, default='ETTm1_96_96')
    parser.add_argument('--model', type=str, default='iTransformer')
    parser.add_argument('--data', type=str, default='ETTm1')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/')
    parser.add_argument('--data_path', type=str, default='ETTm1.csv')
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='t')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--distil', action='store_false', default=True)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--output_attention', action='store_true', default=False)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--des', type=str, default='Exp')
    parser.add_argument('--use_gpu', type=bool, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_multi_gpu', action='store_true', default=False)
    parser.add_argument('--exp_name', type=str, default='MTSF')
    parser.add_argument('--channel_independence', type=bool, default=False)
    parser.add_argument('--inverse', action='store_true', default=False)
    parser.add_argument('--class_strategy', type=str, default='projection')
    parser.add_argument('--use_norm', type=int, default=True)
    parser.add_argument('--history_len', type=int, default=24, help='Jumlah prediksi lampau untuk median error')
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--split', type=str, default='both', choices=['val', 'test', 'both'])

    args = parser.parse_args()
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
        args.model_id, args.model, args.data, args.features,
        args.seq_len, args.label_len, args.pred_len,
        args.d_model, args.n_heads, args.e_layers, args.d_layers, args.d_ff,
        args.factor, args.embed, args.distil, args.des, args.class_strategy, 0
    )

    exp = Exp_Long_Term_Forecast(args)
    ckpt_path = os.path.join(args.checkpoints, setting, 'checkpoint.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan di {ckpt_path}. Jalankan run.py terlebih dahulu!"
        )
    print(f"Memuat checkpoint: {ckpt_path}")
    exp.model.load_state_dict(torch.load(ckpt_path, map_location=exp.device))

    out_dir = './results_p02/'
    os.makedirs(out_dir, exist_ok=True)

    summary = {"setting": setting, "history_len": args.history_len}
    w_fixed, val_res, val_audit = evaluate_split(exp, args, 'val', None, out_dir)
    summary["w_fixed_from_val"] = w_fixed
    summary["val_results"] = val_res
    summary["val_audit_example"] = val_audit

    if args.split in ('test', 'both'):
        _, test_res, test_audit = evaluate_split(exp, args, 'test', w_fixed, out_dir)
        summary["test_results"] = test_res
        summary["test_audit_example"] = test_audit

    summary_path = os.path.join(out_dir, f"summary_h{args.history_len}.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nRingkasan lengkap disimpan ke: {summary_path}")


if __name__ == '__main__':
    main()
