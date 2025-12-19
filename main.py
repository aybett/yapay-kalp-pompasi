import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from model import WindkesselModel
from pump import Pump, VADPump
from solver import Solver

# Minimal ve okunur ana betik
# - Doğrulama: `validate_params`
# - Çözüm: RK4 ve Euler
# - Metrikler: MAP, sistolik/diyastolik, RMSE
# - VAD Etkinlik Analizi: Normal vs (Kalp Yetmezliği + VAD)


# Basit parametre doğrulaması (fizyolojik aralıkları sınırlar)
def validate_params(params):
    p = dict(params)
    bounds = {
        'SV': (30.0, 150.0), 'HR': (30.0, 150.0),
        'C': (0.3, 4.0), 'R1': (0.01, 0.2), 'R2': (0.2, 5.0),
        'P0': (40.0, 140.0), 'P_out': (0.0, 20.0)
    }
    for k, (lo, hi) in bounds.items():
        if k in p:
            v = float(p[k])
            if v < lo or v > hi:
                print(f"⚠️ '{k}'={v} aralık dışı, sınırlandırıldı [{lo},{hi}]")
                p[k] = max(lo, min(hi, v))
    p.setdefault('SV', 70.0)
    p.setdefault('HR', 60.0)
    p.setdefault('shape', 6.0)
    p.setdefault('P_out', 0.0)
    return p
    return p


def run_scenario(params, vad_flow=0.0, vad_duty=0.35, sim_time=6.0, dt=0.001):
    params = validate_params(params)
    model = WindkesselModel(R1=params['R1'], C=params['C'], R2=params['R2'], P_out=params['P_out'])
    pump = Pump(stroke_volume=params['SV'], HR=params['HR'], shape=params.get('shape', 6.0))
    vad_pump = VADPump(pump_flow=vad_flow, pulsatile=False, HR=params['HR']) if vad_flow > 0 else None
    if vad_pump is not None:
        # Configure VAD to assist during systole (duty cycle)
        vad_pump.duty = float(vad_duty)
    solver = Solver(model, pump, vad_pump)

    t = np.arange(0, sim_time, dt)
    state0 = np.array([params.get('P0', 80.0)])
    states_rk4 = solver.rk4(state0, t)
    states_eu = solver.euler(state0, t)
    srk = states_rk4[:, 0]
    seu = states_eu[:, 0]
    traces = {'pump_flow': np.array([pump.flow(tt) for tt in t]),
              'vad_flow': np.array([vad_pump.flow(tt) if vad_pump is not None else 0.0 for tt in t])}

    steady = slice(int(len(t)*0.5), None)
    MAP = solver.compute_MAP(t[steady], srk[steady])
    syst = solver.compute_systolic(srk[steady])
    dias = solver.compute_diastolic(srk[steady])
    pp = solver.compute_pulse_pressure(srk[steady])
    rmse = solver.rmse(srk, seu)
    max_err = solver.max_error(srk, seu)

    out = {'t': t, 'P_rk4': srk, 'P_euler': seu,
           'MAP_rk4': MAP, 'systolic_rk4': syst, 'diastolic_rk4': dias,
           'pulse_pressure': pp, 'rmse': rmse, 'max_error': max_err,
           'SV_param': params.get('SV'), 'HR_param': params.get('HR'), 'R2_param': params.get('R2'), 'P_out': params.get('P_out')}
    out.update(traces)
    return out


def compute_error_metrics(normal_result, hf_vad_result):
    """
    Normal ile (Kalp Yetmezliği + VAD) arasındaki hata metriklerini hesapla
    """
    # Steady-state bölgesini kullan (son %50)
    steady = slice(int(len(normal_result['t'])*0.5), None)
    
    P_normal = normal_result['P_rk4'][steady]
    t_normal = normal_result['t'][steady]
    P_hf_vad = hf_vad_result['P_rk4']
    t_hf_vad = hf_vad_result['t']
    # Interpolate to common timebase (use normal's steady-state timebase)
    P_hf_vad_interp = np.interp(t_normal, t_hf_vad, P_hf_vad)

    # Dalga formu RMSE on common grid
    rmse = np.sqrt(np.mean((P_normal - P_hf_vad_interp)**2))
    
    # MAP difference
    map_diff = abs(normal_result['MAP_rk4'] - hf_vad_result['MAP_rk4'])
    # Systolic/diastolic/pulse differences
    sys_diff = abs(normal_result['systolic_rk4'] - hf_vad_result['systolic_rk4'])
    dia_diff = abs(normal_result['diastolic_rk4'] - hf_vad_result['diastolic_rk4'])
    pp_diff = abs(normal_result['pulse_pressure'] - hf_vad_result['pulse_pressure'])
    
    return {
        'waveform_rmse': rmse,
        'MAP_diff': map_diff,
        'systolic_diff': sys_diff,
        'diastolic_diff': dia_diff,
        'pulse_pressure_diff': pp_diff
    }



def plot_euler_rk4_error(result, fname):
    t = result['t']
    P_eu = result['P_euler']
    P_rk = result['P_rk4']

    # SADECE TEK KALP DÖNGÜSÜ (örnek: 2–3 s)
    mask = (t >= 2.15) & (t <= 2.8)

    t_plot = t[mask] - t[mask][0]
    err = np.abs(P_eu[mask] - P_rk[mask])

    plt.figure(figsize=(10,4))
    plt.plot(t_plot, err, 'k', linewidth=2)
    plt.xlabel("Zaman (s)")
    plt.ylabel("|Euler − RK4| (mmHg)")
    plt.title("Euler–RK4 Nümerik Hata (Tek Kardiyak Döngü)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()




# Removed diagnostic and calibration helpers to keep script minimal.


def plot_comparison(normal, hf, hf_vad, fname):
    """
    Normal, Kalp Yetmezliği ve Kalp Yetmezliği+VAD karşılaştırması
    """
    plt.figure(figsize=(12, 6))
    
    # Sadece son 2 saniyeyi göster (steady-state)
    start_idx = int(len(normal['t']) * 0.5)
    t_plot = normal['t'][start_idx:] - normal['t'][start_idx]
    
    plt.plot(t_plot, normal['P_rk4'][start_idx:], '-b', linewidth=2, label='Normal', alpha=0.8)
    plt.plot(t_plot, hf['P_rk4'][start_idx:], '--r', linewidth=2, label='Kalp Yetmezliği', alpha=0.8)
    plt.plot(t_plot, hf_vad['P_rk4'][start_idx:], '-.g', linewidth=2, label='Kalp Yetmezliği + VAD', alpha=0.8)
    
    plt.xlabel('Zaman (s)', fontsize=11)
    plt.ylabel('Arteriyel Basınç (mmHg)', fontsize=11)
    plt.title('Basınç Dalga Formları Karşılaştırması', fontsize=12, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=200)
    plt.close()








if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VAD Etkinlik Analizi - Windkessel Simülasyonu')
    parser.add_argument('--open', action='store_true', help='Grafikleri aç')
    args = parser.parse_args()

    FIGDIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
    os.makedirs(FIGDIR, exist_ok=True)

    # AYNI KİŞİNİN FARKLI DURUMLARINI MODELLİYORUZ
    # Baseline parametreler (aynı kişi)
    # Baseline (typical large-artery parameters)
    baseline = {'R1': 0.04, 'C': 1.6, 'R2': 1.0, 'P0': 80.0, 'P_out': 0.0}

    # 1) Normal (healthy): typical stroke volume ~65-85 mL, HR 60-80 bpm
    normal_params = {**baseline, 'SV': 75.0, 'HR': 65.0, 'shape': 6.0}

    # 2) Heart failure (same individual): reduced stroke volume, compensatory higher HR,
    #    reduced arterial compliance and modestly increased peripheral resistance
    hf_params = {**baseline, 'SV': 45.0, 'HR': 80.0, 'shape': 5.0,
                 'C': 1.0, 'R2': 1.2}

    print('\n' + '='*60)
    print('VAD ETKİNLİK ANALİZİ - Aynı Kişinin Farklı Durumları')
    print('='*60)
    
    print('\n--- 1) NORMAL (Sağlıklı) DURUM ---')
    # Run normal scenario
    res_normal = run_scenario(normal_params, vad_flow=0.0, sim_time=6.0, dt=0.001)
    print(f"MAP = {res_normal['MAP_rk4']:.1f} mmHg")
    print(f"Sistolik = {res_normal['systolic_rk4']:.1f} mmHg")
    print(f"Diyastolik = {res_normal['diastolic_rk4']:.1f} mmHg")
    print(f"Nabız Basıncı = {res_normal['pulse_pressure']:.1f} mmHg")

    print('\n--- 2) KALP YETMEZLİĞİ DURUMU ---')
    res_hf = run_scenario(hf_params, vad_flow=0.0, sim_time=6.0, dt=0.001)
    print(f"MAP = {res_hf['MAP_rk4']:.1f} mmHg")
    print(f"Sistolik = {res_hf['systolic_rk4']:.1f} mmHg")
    print(f"Diyastolik = {res_hf['diastolic_rk4']:.1f} mmHg")
    print(f"Nabız Basıncı = {res_hf['pulse_pressure']:.1f} mmHg")

    print('\n--- 3) KALP YETMEZLİĞİ + VAD DURUMU ---')
    # VAD akış hızı: daha fizyolojik bir destek seçildi (kısmi destek ~2–4 L/min)
    vad_flow_rate = 10.0  # mL/s (~1.8 L/min, daha ölçülü kısmi destek)
    vad_duty = 0.40       # VAD'i sistole yakın zaman diliminde çalıştır (sistolik destek)
    res_hf_vad = run_scenario(hf_params, vad_flow=vad_flow_rate, vad_duty=vad_duty, sim_time=6.0, dt=0.001)
    print(f"VAD Akış Hızı = {vad_flow_rate} mL/s, Duty = {vad_duty:.2f}")
    print(f"MAP = {res_hf_vad['MAP_rk4']:.1f} mmHg")
    print(f"Sistolik = {res_hf_vad['systolic_rk4']:.1f} mmHg")
    print(f"Diyastolik = {res_hf_vad['diastolic_rk4']:.1f} mmHg")
    print(f"Nabız Basıncı = {res_hf_vad['pulse_pressure']:.1f} mmHg")

    print('\n' + '='*60)
    print('HATA ANALİZİ: Normal vs (Kalp Yetmezliği + VAD)')
    print('='*60)
    errors = compute_error_metrics(res_normal, res_hf_vad)
    # ==============================
    # Euler – RK4 Nümerik Hata Analizi
    # ==============================

    # steady-state penceresi (%60–%90 arası)
    N = len(res_normal['t'])
    i0 = int(0.6 * N)
    i1 = int(0.9 * N)

    t_err = res_normal['t'][i0:i1] - res_normal['t'][i0]

    P_rk4 = res_normal['P_rk4'][i0:i1]
    P_euler = res_normal['P_euler'][i0:i1]

    error = P_euler - P_rk4

    # --- metrikler ---
    rmse_err = np.sqrt(np.mean(error**2))
    mae_err = np.mean(np.abs(error))
    max_err = np.max(np.abs(error))

    print('\n--- Euler – RK4 Nümerik Hata ---')
    print(f'RMSE = {rmse_err:.4f} mmHg')
    print(f'MAE  = {mae_err:.4f} mmHg')
    print(f'Max  = {max_err:.4f} mmHg')

    # --- hata grafiği ---
    plt.figure(figsize=(10,4))
    plt.plot(t_err, error, color='purple', linewidth=2)
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.xlabel('Zaman (s)')
    plt.ylabel('Basınç Hatası (Euler - RK4) [mmHg]')
    plt.title('Euler – RK4 Nümerik Hata (Steady-State)')
    plt.grid(alpha=0.3)

    plt.text(
        0.98, 0.02,
        f'RMSE={rmse_err:.3f} mmHg\nMAE={mae_err:.3f} mmHg',
        transform=plt.gca().transAxes,
        ha='right', va='bottom'
    )

    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, 'euler_rk4_error.png'), dpi=200)
    plt.close()

    # compute improvements relative to HF (before = hf, after = hf_vad)
    def pct_improve(normal, before, after):
        b = abs(before - normal)
        a = abs(after - normal)
        if b < 1e-8:
            return 0.0
        return 100.0 * (b - a) / b

    # waveform RMSE improvement (interpolate hf and hf_vad to normal's steady-state timebase)
    t_ss = res_normal['t'][int(len(res_normal['t'])*0.5):]
    P_hf_ss = np.interp(t_ss, res_hf['t'], res_hf['P_rk4'])
    P_hf_vad_ss = np.interp(t_ss, res_hf_vad['t'], res_hf_vad['P_rk4'])
    rmse_before = np.sqrt(np.mean((P_hf_ss - res_normal['P_rk4'][int(len(res_normal['t'])*0.5):])**2))
    rmse_after = np.sqrt(np.mean((P_hf_vad_ss - res_normal['P_rk4'][int(len(res_normal['t'])*0.5):])**2))
    wave_imp = 100.0 * (rmse_before - rmse_after) / rmse_before if rmse_before > 1e-8 else 0.0

    errors['MAP_improvement_pct'] = pct_improve(res_normal['MAP_rk4'], res_hf['MAP_rk4'], res_hf_vad['MAP_rk4'])
    errors['systolic_improvement_pct'] = pct_improve(res_normal['systolic_rk4'], res_hf['systolic_rk4'], res_hf_vad['systolic_rk4'])
    errors['diastolic_improvement_pct'] = pct_improve(res_normal['diastolic_rk4'], res_hf['diastolic_rk4'], res_hf_vad['diastolic_rk4'])
    errors['pp_improvement_pct'] = pct_improve(res_normal['pulse_pressure'], res_hf['pulse_pressure'], res_hf_vad['pulse_pressure'])
    errors['waveform_improvement_pct'] = wave_imp

    print(f"\nDalga Formu RMSE (önce) = {rmse_before:.2f} mmHg, (sonra) = {rmse_after:.2f} mmHg, iyileşme = {wave_imp:.1f}%")
    print(f"MAP Farkı = {errors['MAP_diff']:.2f} mmHg, MAP'e Yaklaştırma = {errors['MAP_improvement_pct']:.1f}%")
    print(f"Sistolik Farkı = {errors['systolic_diff']:.2f} mmHg, Sistolik Yaklaştırma = {errors['systolic_improvement_pct']:.1f}%")
    print(f"Diyastolik Farkı = {errors['diastolic_diff']:.2f} mmHg, Diyastolik Yaklaştırma = {errors['diastolic_improvement_pct']:.1f}%")
    print(f"Nabız Basıncı Farkı = {errors['pulse_pressure_diff']:.2f} mmHg, Nabız Basıncı Yaklaştırma = {errors['pp_improvement_pct']:.1f}%")
    
    print('\n--- DEĞERLENDİRME ---')
    # MAP hata (VAD sonrası) yüzde olarak
    map_error_pct = 100.0 * abs(res_hf_vad['MAP_rk4'] - res_normal['MAP_rk4']) / max(1e-6, res_normal['MAP_rk4'])
    if map_error_pct < 5:
        print("✓ VAD, MAP'ı normale çok yakın getirdi (<%5 hata)")
    elif map_error_pct < 10:
        print("✓ VAD, MAP'ı normale makul derecede yaklaştırdı (<%10 hata)")
    else:
        print("⚠ VAD ile MAP hala normalden uzak (>%10 hata)")
    print(f"MAP sonrası hata = {map_error_pct:.1f}% (küçük değer daha iyi)")

    # Grafikleri kaydet 
    plot_comparison(res_normal, res_hf, res_hf_vad, os.path.join(FIGDIR, 'comparison_waveforms.png'))
    plot_euler_rk4_error(
    res_normal,
    os.path.join(FIGDIR, "euler_rk4_error.png")
)



  
    print('\n' + '='*60)
    print(f'Grafikler kaydedildi: {os.path.abspath(FIGDIR)}')
    print('- comparison_waveforms.png: Normal / HF / HF+VAD basınç dalga formları')
    print('- error_analysis_line.png: Hata analizi - Basınç farkı zaman serisi (Normal - HF+VAD)')
    print('='*60)