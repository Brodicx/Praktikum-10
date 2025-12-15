import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st


def load_and_prepare(path: str):
    data = pd.read_csv(path)
    data["Date"] = pd.to_datetime(data["Date"])
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data = data[["Date", "Price"]].dropna().sort_values("Date").reset_index(drop=True)

    base_date = data["Date"].min()
    t = (data["Date"] - base_date).dt.days.values.astype(float)
    y_data = data["Price"].values.astype(float)
    y_min, y_max = y_data.min(), y_data.max()
    y_norm = (y_data - y_min) / (y_max - y_min)
    return t, y_norm, y_min, y_max


def logistic_model(t, P, params):
    r, K = params
    return r * P * (1 - P / K)


def rk4_step(f, t, y, h, params):
    k1 = f(t, y, params)
    k2 = f(t + h / 2, y + h * k1 / 2, params)
    k3 = f(t + h / 2, y + h * k2 / 2, params)
    k4 = f(t + h, y + h * k3, params)
    return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate_rk4(t, y0, r, K):
    params = (r, K)
    default_h = np.diff(t).mean() if len(t) > 1 else 1.0
    y_sim = [y0]
    y = y0
    for i in range(1, len(t)):
        h_step = max(t[i] - t[i - 1], default_h)
        y = rk4_step(logistic_model, t[i - 1], y, h_step, params)
        y_sim.append(y)
    return np.array(y_sim)


def grid_search(t, y_norm, r_candidates, k_candidates):
    best = {"rmse": np.inf, "r": None, "K": None, "sim": None}
    for r in r_candidates:
        for K in k_candidates:
            sim = simulate_rk4(t, y_norm[0], r, K)
            rmse = np.sqrt(np.mean((y_norm - sim) ** 2))
            if rmse < best["rmse"]:
                best = {"rmse": rmse, "r": r, "K": K, "sim": sim}
    return best


def build_plot(t, y_norm, y_sim, r, K, rmse):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(t, y_norm, label="Data Asli (normalisasi)", color="tab:blue")
    ax.plot(t, y_sim, label="Simulasi RK4", color="tab:orange")
    ax.set_xlabel("Waktu (hari sejak awal)")
    ax.set_ylabel("Nilai (0-1)")
    ax.legend()
    ax.set_title(f"Overlay Data vs RK4 | r={r:.3f}, K={K:.3f}, RMSE={rmse:.4f}")
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="Simulasi RK4 Portofolio", layout="wide")
    st.title("Simulasi RK4 Portofolio (Streamlit)")
    st.write("Overlay data asli (normalisasi) vs simulasi logistic dengan RK4.")

    data_path = "financial_portfolio_data.csv"
    t, y_norm, y_min, y_max = load_and_prepare(data_path)

    # Sidebar untuk parameter grid
    with st.sidebar:
        st.header("Pengaturan Grid Search")
        r_min, r_max, r_steps = 0.01, 1.0, 20
        k_min, k_max, k_steps = 0.8, 1.5, 15
        r_candidates = np.linspace(r_min, r_max, r_steps)
        k_candidates = np.linspace(k_min, k_max, k_steps)
        st.caption(f"r ∈ [{r_min}, {r_max}], {r_steps} titik\nK ∈ [{k_min}, {k_max}], {k_steps} titik")

    best = grid_search(t, y_norm, r_candidates, k_candidates)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("r (laju)", f"{best['r']:.3f}")
    col2.metric("K (daya dukung)", f"{best['K']:.3f}")
    col3.metric("RMSE", f"{best['rmse']:.4f}")
    col4.metric("Min Harga", f"{y_min:.2f}")
    col5.metric("Maks Harga", f"{y_max:.2f}")

    fig = build_plot(t, y_norm, best["sim"], best["r"], best["K"], best["rmse"])
    st.pyplot(fig, clear_figure=True, use_container_width=True)

    st.markdown("### Interpretasi singkat")
    st.markdown(
        "- r semakin besar → kurva naik lebih cepat.\n"
        "- K mengatur batas atas normalisasi (0-1); dekat 1 berarti stabil di puncak.\n"
        "- RMSE rendah menandakan simulasi mendekati pola data. Rapatkan grid untuk akurasi lebih tinggi."
    )


if __name__ == "__main__":
    main()
