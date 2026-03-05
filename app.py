import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict
import math

# ==========================================
# 1. KONFIGURASI & SETUP (PARAMETER TANGKI)
# ==========================================

@dataclass
class TankConfig:
    """Konfigurasi parameter fisik tangki air"""
    radius: float = 1.0          # meter
    max_height: float = 5.0      # meter
    q_in: float = 0.05           # m^3/detik (Debit masuk)
    q_out: float = 0.03          # m^3/detik (Debit keluar)
    initial_height: float = 0.0  # meter (Tinggi air awal)
    simulation_time: float = 600.0 # detik
    time_step: float = 1.0         # detik
    
    base_area: float = field(init=False)
    max_volume: float = field(init=False)

    def __post_init__(self):
        self.base_area = math.pi * (self.radius ** 2)
        self.max_volume = self.base_area * self.max_height
        
        if self.initial_height > self.max_height:
            self.initial_height = self.max_height

# ==========================================
# 2. MODEL FISIKA & MATEMATIKA (ODE)
# ==========================================

class TankSystem:
    def __init__(self, config: TankConfig):
        self.config = config

    def calculate_net_flow(self, current_height: float) -> float:
        """Kalkulasi aliran netto dengan mempertimbangkan boundary conditions (kosong/luberk)"""
        q_in_actual = self.config.q_in
        q_out_actual = self.config.q_out

        # Proteksi Tangki Kosong
        if current_height <= 0.001 and q_out_actual > q_in_actual:
            q_out_actual = q_in_actual
            
        # Proteksi Tangki Penuh (Overflow)
        if current_height >= self.config.max_height and q_in_actual > q_out_actual:
            q_in_actual = q_out_actual

        return q_in_actual - q_out_actual

    def system_equations(self, t: float, y: np.ndarray) -> np.ndarray:
        """Model ODE: dh/dt = (Q_in - Q_out) / Area"""
        h = y[0]
        net_flow = self.calculate_net_flow(h)
        dh_dt = net_flow / self.config.base_area
        
        # Hard stop limiters untuk integritas solver
        if h <= 0 and dh_dt < 0:
            dh_dt = 0.0
        elif h >= self.config.max_height and dh_dt > 0:
            dh_dt = 0.0
            
        return np.array([dh_dt])

# ==========================================
# 3. SIMULATOR
# ==========================================

class Simulator:
    def __init__(self, config: TankConfig):
        self.config = config
        self.system = TankSystem(config)
        self.history = {}

    def run(self) -> Dict:
        t_span = (0, self.config.simulation_time)
        t_eval = np.arange(0, self.config.simulation_time, self.config.time_step)
        y0 = np.array([self.config.initial_height])

        solution = solve_ivp(
            fun=self.system.system_equations,
            t_span=t_span, y0=y0, t_eval=t_eval,
            method='RK45', rtol=1e-6, atol=1e-9
        )

        time_min = solution.t / 60.0
        height = np.clip(solution.y[0], 0, self.config.max_height)
        volume = height * self.config.base_area
        
        # Kalkulasi Derivatif (dh/dt) untuk analisis
        dh_dt = np.array([self.system.system_equations(t, [h])[0] for t, h in zip(solution.t, height)])

        self.history = {
            'time': time_min, 'height': height, 'volume': volume, 'dh_dt': dh_dt * 60 # per menit
        }
        return self._extract_metrics()

    def _extract_metrics(self) -> Dict:
        h = self.history['height']
        t = self.history['time']
        
        # Deteksi Waktu Penuh & Kosong
        idx_full = np.where(h >= self.config.max_height - 0.005)[0]
        idx_empty = np.where(h <= 0.005)[0]

        time_full = t[idx_full[0]] if len(idx_full) > 0 and self.config.q_in > self.config.q_out else None
        time_empty = t[idx_empty[0]] if len(idx_empty) > 0 and self.config.q_out > self.config.q_in else None

        return {
            'time_to_full': time_full,
            'time_to_empty': time_empty,
            'final_vol': self.history['volume'][-1],
            'is_overflow': len(idx_full) > 0 and self.config.q_in > self.config.q_out,
            'is_dry': len(idx_empty) > 0 and self.config.q_out > self.config.q_in
        }

# ==========================================
# 4. VISUALISASI ENGINEER (PLOTLY)
# ==========================================

class DashboardVisuals:
    @staticmethod
    def plot_main_analysis(history, config):
        fig = make_subplots(
            rows=2, cols=1, 
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=("Profil Ketinggian Air (m)", "Laju Perubahan Ketinggian (dh/dt) [m/menit]")
        )

        # Plot Ketinggian
        fig.add_trace(go.Scatter(
            x=history['time'], y=history['height'],
            mode='lines', name='Ketinggian Aktual',
            line=dict(color='#0078D7', width=3),
            fill='tozeroy', fillcolor='rgba(0, 120, 215, 0.2)'
        ), row=1, col=1)

        fig.add_hline(y=config.max_height, line_dash="dash", line_color="#E81123", 
                      annotation_text="Kapasitas Maksimal", row=1, col=1)

        # Plot Derivatif
        fig.add_trace(go.Scatter(
            x=history['time'], y=history['dh_dt'],
            mode='lines', name='Laju Perubahan',
            line=dict(color='#FF8C00', width=2)
        ), row=2, col=1)

        fig.update_layout(height=600, template='plotly_white', hovermode='x unified', margin=dict(t=50, b=40))
        fig.update_yaxes(title_text="Tinggi (m)", row=1, col=1)
        fig.update_yaxes(title_text="dh/dt (m/mnt)", row=2, col=1)
        fig.update_xaxes(title_text="Waktu (Menit)", row=2, col=1)
        
        return fig

    @staticmethod
    def plot_tank_gauge(current_vol, max_vol):
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = current_vol,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Volume Akhir (m³)", 'font': {'size': 18}},
            gauge = {
                'axis': {'range': [None, max_vol], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "#00A4EF"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, max_vol*0.2], 'color': 'rgba(232, 17, 35, 0.3)'}, # Low warning
                    {'range': [max_vol*0.8, max_vol], 'color': 'rgba(255, 140, 0, 0.3)'} # High warning
                ]
            }
        ))
        fig.update_layout(height=300, margin=dict(t=50, b=20, l=20, r=20))
        return fig

# ==========================================
# 5. ANTARMUKA STREAMLIT
# ==========================================

def main():
    st.set_page_config(page_title="Simulasi Sistem Tangki Air", layout="wide", page_icon="🌊")
    
    st.title("💧 Simulasi Dinamika Sistem Tangki Air")
    st.markdown("""
    **Dashboard Analitik Engineer** | Modul 4: Continuous Simulation (Studi Kasus 2.1)
    Gunakan dashboard ini untuk membuktikan secara matematis kelima pertanyaan studi kasus Anda.
    """)

    # Sidebar Panel
    with st.sidebar:
        st.header("⚙️ Konfigurasi Sistem")
        
        st.subheader("1. Dimensi Tangki")
        col1, col2 = st.columns(2)
        radius = col1.number_input("Radius (m)", min_value=0.5, max_value=10.0, value=1.0, step=0.1)
        max_height = col2.number_input("Tinggi (m)", min_value=1.0, max_value=20.0, value=5.0, step=0.5)
        
        st.subheader("2. Operasional Debit")
        q_in = st.slider("Debit Masuk ($Q_{in}$) [m³/dtk]", 0.0, 0.5, 0.05, 0.01)
        q_out = st.slider("Debit Keluar ($Q_{out}$) [m³/dtk]", 0.0, 0.5, 0.03, 0.01)
        
        st.subheader("3. Kondisi Awal & Simulasi")
        initial_height = st.slider("Ketinggian Awal Air (m)", 0.0, max_height, 0.0, 0.1)
        sim_time_min = st.slider("Durasi Simulasi (Menit)", 1, 120, 30, 1)

    # Eksekusi Simulasi
    config = TankConfig(radius, max_height, q_in, q_out, initial_height, sim_time_min * 60.0)
    simulator = Simulator(config)
    
    with st.spinner("Mengintegrasikan Persamaan Diferensial..."):
        metrics = simulator.run()
    
    # Header Panel - Key Performance Indicators (KPI)
    st.markdown("### 📊 Status Metrik Utama")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    
    kpi1.metric("Kapasitas Maksimal", f"{config.max_volume:.2f} m³")
    
    if metrics['time_to_full']:
        kpi2.metric("Waktu ke Penuh (Overflow)", f"{metrics['time_to_full']:.2f} Mnt", delta="Meluap", delta_color="inverse")
    else:
        kpi2.metric("Waktu ke Penuh", "Aman / Tidak Tercapai")

    if metrics['time_to_empty']:
        kpi3.metric("Waktu ke Kosong (Dry)", f"{metrics['time_to_empty']:.2f} Mnt", delta="Kekeringan", delta_color="inverse")
    else:
        kpi3.metric("Waktu ke Kosong", "Aman / Tidak Tercapai")
        
    status_color = "🔴" if metrics['is_overflow'] or metrics['is_dry'] else "🟢"
    status_text = "Sistem Gagal (Overflow/Dry)" if metrics['is_overflow'] or metrics['is_dry'] else "Sistem Stabil"
    kpi4.metric("Integritas Sistem", f"{status_color} {status_text}")

    st.divider()

    # Visualisasi Utama
    col_chart, col_gauge = st.columns([3, 1])
    
    with col_chart:
        fig_main = DashboardVisuals.plot_main_analysis(simulator.history, config)
        st.plotly_chart(fig_main, use_container_width=True)
        
    with col_gauge:
        st.markdown("<h4 style='text-align: center;'>Kondisi Akhir Tangki</h4>", unsafe_allow_html=True)
        fig_gauge = DashboardVisuals.plot_tank_gauge(metrics['final_vol'], config.max_volume)
        st.plotly_chart(fig_gauge, use_container_width=True)

    # Panel Analisis untuk Video YouTube
    st.markdown("### 📝 Pemandu Analisis untuk Presentasi (Artefak 1 & 2)")
    with st.expander("Klik untuk melihat panduan menjawab 5 Pertanyaan Studi Kasus berdasarkan data di atas", expanded=True):
        st.markdown(f"""
        **1. Waktu Mengisi Penuh:**
        Gunakan grafik untuk membuktikan laju. Saat $Q_{{in}} = {config.q_in}$ dan $Q_{{out}} = 0$, tangki akan penuh dalam waktu `Volume Maks / Q_in`. Cocokkan perhitungan manual Anda dengan metrik di atas.
        
        **2. Waktu Mengosongkan:**
        Set $Q_{{in}} = 0$ dan $Q_{{out}} = {config.q_out}$ dengan tinggi awal maksimum. Laju grafiknya (dh/dt) akan bernilai negatif konstan.
        
        **3. Profil Ketinggian:**
        Jelaskan mengapa grafiknya berbentuk linier miring. Ini karena model berasumsi debit pompa konstan (tidak dipengaruhi tekanan hidrostatis gravitasi Torricelli).
        
        **4. Pengisian & Pengosongan Bersamaan:**
        Saat $Q_{{in}} = {config.q_in}$ dan $Q_{{out}} = {config.q_out}$, akumulasi netto adalah `{config.q_in - config.q_out}` m³/dtk. Jika positif, grafik naik perlahan. Jika negatif, grafik turun.
        
        **5. Menentukan Ukuran Optimal (Sangat Penting):**
        Ukuran optimal dicapai jika kapasitas tangki ($V_{{max}}$) lebih besar dari defisit kumulatif harian. Anda bisa menghitungnya dengan: $V_{{optimal}} > (Q_{{out}} - Q_{{in}}) \\times \text{{Waktu Beban Puncak}}$.
        """)

if __name__ == "__main__":
    main()