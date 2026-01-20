import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.signal import welch
from numpy.fft import fft
from sklearn.decomposition import PCA


def compute_magnitude(df):
    return np.sqrt(df["ax"]**2 + df["ay"]**2 + df["az"]**2)


def basic_stats(signal):
    return {
        "mean": np.mean(signal),
        "std_dev": np.std(signal),
        "var": np.var(signal),
        "median": np.median(signal),
        "min": np.min(signal),
        "max": np.max(signal),
        "iqr": np.percentile(signal, 75) - np.percentile(signal, 25),
        "skewness": skew(signal),
        "kurtosis": kurtosis(signal),
        "rms": np.sqrt(np.mean(signal**2)),
        "energy": np.sum(signal**2),
    }


def fft_features(signal, fs=100):
    freqs, psd = welch(signal, fs=fs)
    dom_freq = freqs[np.argmax(psd)]

    return {
        "fft_mean": np.mean(psd),
        "fft_std_dev": np.std(psd),
        "fft_energy": np.sum(psd),
        "fft_dom_freq": dom_freq,
        "fft_entropy": -np.sum(psd * np.log(psd + 1e-8)),
    }


def extract_tremor_features(raw_df):
    required = {"ax", "ay", "az"}
    if not required.issubset(raw_df.columns):
        raise ValueError("RAW tremor CSV must contain ax, ay, az columns")

    mag = compute_magnitude(raw_df)

    features = {}

    # ---- Magnitude features ----
    mag_stats = basic_stats(mag)
    for k, v in mag_stats.items():
        features[f"Magnitude_{k}"] = v

    mag_fft = fft_features(mag)
    for k, v in mag_fft.items():
        features[f"Magnitude_{k}"] = v

    # ---- PCA features ----
    pca = PCA(n_components=1)
    pc1 = pca.fit_transform(raw_df[["ax", "ay", "az"]]).flatten()

    pc1_stats = basic_stats(pc1)
    for k, v in pc1_stats.items():
        features[f"PC1_{k}"] = v

    pc1_fft = fft_features(pc1)
    for k, v in pc1_fft.items():
        features[f"PC1_{k}"] = v

    # ---- Constancy of rest ----
    features["Constancy_of_rest"] = np.mean(np.abs(mag) < 0.05)

    return pd.DataFrame([features])
