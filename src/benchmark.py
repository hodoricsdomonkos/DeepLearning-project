import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from model import MyModel1

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data"
CKPT = PROJECT_ROOT / "checkpoints" / "best_model.pt"

DT = 0.01
SEED = 42
NEAR_THRESHOLD = 0.5

# Adatbetöltés
def sum_by_lanes(df):
    s1 = np.zeros(len(df))
    s2 = np.zeros(len(df))
    for i in range(1, 9):
        if f"T{i}" in df.columns:
            s1 += df[f"T{i}"].to_numpy()
    for i in range(9, 17):
        if f"T{i}" in df.columns:
            s2 += df[f"T{i}"].to_numpy()
    return np.stack([s1, s2])

def load_measurement(csv_path):
    df = pd.read_csv(csv_path)
    with open(Path(csv_path).with_suffix(".json"), encoding="utf8") as f:
        models = json.load(f)["models"]
    return df["t"].to_numpy(), sum_by_lanes(df), models

def load_test_set(test_dir=DATA / "test"):
    test_dir = Path(test_dir)
    rel = lambda p: p.relative_to(test_dir).as_posix()
    csvs = sorted(test_dir.rglob("*.csv"), key=rel)
    left_files = [p for p in csvs if "left" in p.relative_to(test_dir).parts]
    right_files = [p for p in csvs if "right" in p.relative_to(test_dir).parts]
    rights = [load_measurement(f) for f in tqdm(right_files, desc="Jobb sávos mérések")]
    return dict(root=test_dir, left_files=left_files, right_files=right_files, rights=rights)

# Normalizálás, modell
def load_model(device, ckpt_path=CKPT):
    model = MyModel1().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()
    return model

def normalize(signals):
    zero_mean = [s - s.mean() for s in signals]
    scale = max(np.abs(z).max() for z in zero_mean)
    scale = scale if scale > 0 else 1.0
    return [z / scale for z in zero_mean], scale

def r2_score(y_true, y_pred):
    """
    R² több csatornán együtt: 1 - SS_res / SS_tot, ahol SS_tot csatornánként
    """
    y_true = np.atleast_2d(y_true); y_pred = np.atleast_2d(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=-1, keepdims=True)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

# zavaró jármű
def find_interferer(cur_window, right_models, shift):
    """
    Jobb sávos jármű, amely a célzott jármű főszenzoros időablakával átfed,
    vagy NEAR_THRESHOLD-nál közelebb van hozzá. Több találatnál a legnagyobb
    átfedésű jármű a zavaró.
    """
    best = None
    for rm in right_models:
        ts = [t + shift for t in rm["main_line_axle_times"]]
        o_start, o_end = min(ts), max(ts)
        overlap = max(0.0, min(cur_window[1], o_end) - max(cur_window[0], o_start))
        gap = min(abs(o_start - cur_window[1]), abs(cur_window[0] - o_end))
        if overlap > 0 or gap < NEAR_THRESHOLD:
            key = (overlap, -gap)
            if best is None or key > best[0]:
                best = (key, rm)
    return None if best is None else best[1]

# Esetek generálása és kiértékelése
def iter_cases(model, device, testset, k_rep=3, indices=None, keep_signals=False, seed=SEED):
    """
    Bal sávos tesztmérésenként: célzott jármű + ablak kivágása (mint a dataset.py-ban),
    majd k_rep darab véletlen jobb sávos zavarás.
    """
    root, left_files = testset["root"], testset["left_files"]
    right_files, rights = testset["right_files"], testset["rights"]
    rel = lambda p: p.relative_to(root).as_posix()
    indices = range(len(left_files)) if indices is None else indices

    for i in indices:
        rng = np.random.default_rng(seed * 100000 + i)
        f = left_files[i]
        t, S, models = load_measurement(f)

        # célzott jármű + időablak (dataset.py: _get_vehicle_time_window)
        vi = int(rng.integers(len(models)))
        veh = models[vi]
        at = veh["main_line_axle_times"] + veh["support_line_axle_times"]
        m = (t >= min(at) - 0.1) & (t <= max(at) + 0.1)
        tw, left = t[m], S[:, m]
        L = len(tw)
        cur_window = (min(veh["main_line_axle_times"]), max(veh["main_line_axle_times"]))
        target_mean_w = float(np.mean(veh["weights"]))

        for rep in range(k_rep):
            # véletlen jobb sávos kivágás (dataset.py: __getitem__)
            ri = int(rng.integers(len(rights)))
            tr, Sr, rmodels = rights[ri]
            if len(tr) >= L:
                st = int(rng.integers(0, len(tr) - L + 1))
                right, rt = Sr[:, st:st + L], tr[st:st + L]
            else:
                right = np.pad(Sr, ((0, 0), (0, L - len(tr))))
                rt = tr[0] + np.arange(L) * DT
            interferer = find_interferer(cur_window, rmodels, shift=tw[0] - rt[0])

            # normalizálás pontosan úgy, mint a tanításnál
            combined = left + right
            (c1, c2, l1, l2, _, _), scale = normalize([combined[0], combined[1],
                                                       left[0], left[1], right[0], right[1]])
            x_in = np.stack([c1, c2])                       # interferált bemenet
            target = np.stack([l1, l2])                     # tiszta bal sávos céljel
            x = torch.from_numpy(x_in[None]).float().to(device)
            with torch.no_grad():
                y = model(x)[0].cpu().numpy()
            pred = y[:2].astype(np.float64)                 # bal sávos kimenetek

            r2_raw = r2_score(target, x_in)                 # interferált jel vs. tiszta
            r2_den = r2_score(target, pred)                 # zajszűrt jel vs. tiszta
            case = dict(
                left_index=i, rep=rep, file=rel(f), right=rel(right_files[ri]),
                n_axles=veh["num_of_axles"],
                interfered=interferer is not None,
                weight_ratio=(float(np.mean(interferer["weights"])) / target_mean_w) if interferer else np.nan,
                r2_raw=r2_raw,
                r2_den=r2_den,
                r2_den_T1_T8=r2_score(target[0], pred[0]),
                r2_den_T9_T16=r2_score(target[1], pred[1]),
                delta_r2=r2_den - r2_raw,                   # pozitív = a modell javított
                rmse_raw=rmse(target, x_in),
                rmse_den=rmse(target, pred),
            )
            if keep_signals:
                case.update(t=tw, x_in=x_in, target=target, pred=pred,
                            axle_times=veh["main_line_axle_times"])
            yield case


def run_benchmark(model, device, testset, k_rep=3):
    n = len(testset["left_files"]) * k_rep
    return pd.DataFrame(tqdm(iter_cases(model, device, testset, k_rep), total=n, desc="Kiértékelés"))


def get_case(model, device, testset, left_index, rep):
    for c in iter_cases(model, device, testset, k_rep=rep + 1,
                        indices=[left_index], keep_signals=True):
        if c["rep"] == rep:
            return c

# Statisztikák 
def _describe(s):
    return pd.Series({"Átlag": s.mean(), "Medián": s.median(), "Szórás": s.std(),
                      "Minimum": s.min(), "Maximum": s.max()})


def table_r2(I):
    """R² statisztikák: interferált bemenet vs. zajszűrt kimenet (a tiszta céljelhez képest)."""
    return pd.DataFrame({"R² interferált": _describe(I.r2_raw),
                         "R² zajszűrt": _describe(I.r2_den),
                         "R² zajszűrt (T9-T16)": _describe(I.r2_den_T9_T16),
                         "ΔR²": _describe(I.delta_r2)}).round(3)


def table_categories(I):
    """Hány esetben vitte közelebb a modell a jelet a tiszta jelhez (ΔR² > 0)."""
    n = len(I)
    counts = {"Javulás (R² nőtt)": int((I.delta_r2 > 0).sum()),
              "Romlás (R² csökkent)": int((I.delta_r2 < 0).sum()),
              "Változatlan": int((I.delta_r2 == 0).sum())}
    return pd.DataFrame({"Esetszám": counts,
                         "Arány (%)": {k: round(v / n * 100, 1) for k, v in counts.items()}})


def regression(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m, b = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    res = dict(slope=m, intercept=b, r=r, mean_ratio=x.mean(), n=len(x))
    table = pd.DataFrame({"Érték": [m, b, r, x.mean(), len(x)]},
                         index=["Meredekség (m)", "y-tengely metszet (b)", "Korreláció",
                                "Átlagos súlyarány", "Esetszám"]).round(4)
    return res, table

# Ábrák
def plot_r2_vs_ratio(I, reg, ylim=None, save_path=None):
    """
    Fő ábra: a zajszűrt jel R²-e a súlyarány függvényében
    Zöld: a modell közelebb vitte a jelet a tiszta jelhez (ΔR² > 0), piros: nem.
    """
    x, y = I.weight_ratio.to_numpy(), I.r2_den.to_numpy()
    imp = I.delta_r2.to_numpy() > 0
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(x[imp], y[imp], s=100, c="green", alpha=0.6, edgecolors="black", linewidths=1,
               label="R² improved (vs. interfered input)")
    ax.scatter(x[~imp], y[~imp], s=100, c="red", alpha=0.6, edgecolors="black", linewidths=1,
               label="R² worsened (vs. interfered input)")
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, reg["slope"] * xs + reg["intercept"], color="blue", linewidth=2, label="Linear Regression")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Perfect reconstruction (R² = 1)")
    #if ylim is not None:
        #ax.set_ylim(*ylim)
        #n_out = int(((y < ylim[0]) | (y > ylim[1])).sum())
        #if n_out:
            #ax.text(0.99, 0.01, f"{n_out} pont a megjelenített tartományon kívül",
                    #transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="dimgray")
    ax.set_title("Denoising Performance (R²) vs Interfering Vehicle Weight Ratio", fontsize=14, fontweight="bold")
    ax.set_xlabel("Weight Ratio (Interfering Vehicle / Current Vehicle)", fontsize=12, fontweight="bold")
    ax.set_ylabel("R² (denoised vs. clean signal)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=100)
    return fig, ax


def plot_delta_r2_vs_ratio(I, reg, ylim=None, save_path=None):
    """
    Kiegészítő ábra: ΔR² = R²(zajszűrt) - R²(interferált) a súlyarány függvényében.
    Az interferált R² erősen negatív is lehet, ezért szimmetrikus log skála.
    """
    x, y = I.weight_ratio.to_numpy(), I.delta_r2.to_numpy()
    imp = y > 0
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(x[imp], y[imp], s=100, c="green", alpha=0.6, edgecolors="black", linewidths=1)
    ax.scatter(x[~imp], y[~imp], s=100, c="red", alpha=0.6, edgecolors="black", linewidths=1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, reg["slope"] * xs + reg["intercept"], color="blue", linewidth=2, label="Linear Regression")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1, label="No change")
    #ax.set_yscale("symlog", linthresh=1.0)
    #if ylim is not None:
        #ax.set_ylim(*ylim)
        #n_out = int(((y < ylim[0]) | (y > ylim[1])).sum())
    ax.set_title("R² Improvement vs Interfering Vehicle Weight Ratio", fontsize=14, fontweight="bold")
    ax.set_xlabel("Weight Ratio (Interfering Vehicle / Current Vehicle)", fontsize=12, fontweight="bold")
    ax.set_ylabel("ΔR² (denoised − interfered)\n← Worsening | Improvement →", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=11)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=100)
    return fig, ax


def plot_example_case(case):
    """Interferált bemenet / tiszta céljel / modell kimenet egy esetre, csatornánként."""
    t = case["t"] - case["t"][0]
    t_ax = np.array(case["axle_times"]) - case["t"][0]
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for c, name in enumerate(["T1-T8", "T9-T16"]):
        ax = axs[c]
        ax.plot(t, case["x_in"][c], color="royalblue", label="Interferált bemenet")
        ax.plot(t, case["target"][c], color="black", linewidth=1.5, label="Tiszta céljel")
        ax.plot(t, case["pred"][c], color="crimson", linestyle="--", label="Modell kimenete")
        for ta in t_ax:
            ax.axvline(ta, color="gray", linestyle=":", linewidth=1)
        ax.set_title(f"{name} | R² interferált = {r2_score(case['target'][c], case['x_in'][c]):.3f} | "
                     f"R² zajszűrt = {r2_score(case['target'][c], case['pred'][c]):.3f}", fontweight="bold")
        ax.set_ylabel("Norm. érték")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("Relatív idő [s]")
    fig.suptitle(f"Súlyarány = {case['weight_ratio']:.2f} | összesített R²: "
                 f"{case['r2_raw']:.3f} → {case['r2_den']:.3f}", fontsize=13)
    fig.tight_layout()
    return fig, axs
