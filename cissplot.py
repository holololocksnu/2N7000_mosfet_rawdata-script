import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd 

# =============================================================================
# 1. 사용자 설정
# =============================================================================
# !!! 아래 FILENAME을 실제 생성된 SAMPLES (로우 데이터) 파일 이름으로 바꿔주세요 !!!
FILENAME = "michinciss.txt" 
# 예: "SAMPLES_DATA_2N7000_Ciss_vs_Freq_and_DC_Offset_MultiSweep_v1_....txt"

MOSFET_MODEL_NAME = "2N7000 (34 Sweeps Avg from Raw)" # 내부 식별용 (제목 없음)

# --- [추가] 그래프 스타일 설정 ---
MARKER_SIZE = 1       # 점 크기 조절
CAP_SIZE = 3          # 에러바 캡 크기 조절
LEGEND_FONT_SIZE = 30 # 범례 글꼴 크기

# --- 한글 폰트 설정 ---
try:
    plt.rc('font', family='Malgun Gothic')
    plt.rc('axes', unicode_minus=False)
except Exception:
    print("한글 폰트를 찾을 수 없습니다.")
    pass

# =============================================================================
# 2. 데이터 불러오기 및 처리 (SAMPLES 파일 기준 + 평균/SEM 계산)
# (이 부분은 이전 코드와 동일하게 유지합니다)
# =============================================================================
try:
    df = pd.read_csv(FILENAME, delimiter='\t', comment='#', encoding='utf-8')
    print("파일에서 읽어온 컬럼 이름:", df.columns.tolist())
    dc_col = 'DC_Offset_V'; freq_col = 'Frequency_Hz'; ciss_col = 'Calc_Ciss_F'; phase_col = 'Impedance_Phase_deg'
    required_cols = [dc_col, freq_col, ciss_col, phase_col]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"파일에 필요한 컬럼({required_cols})이 없습니다.")
    def sem(x):
        n = x.count(); return x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    summary_df = df.groupby([dc_col, freq_col]).agg(
        mean_ciss=(ciss_col, 'mean'), sem_ciss=(ciss_col, sem),
        mean_phase=(phase_col, 'mean'), sem_phase=(phase_col, sem)
    ).reset_index()
    unique_dc_offsets = summary_df[dc_col].unique(); unique_dc_offsets.sort()
    print(f"SAMPLES 파일 '{FILENAME}' 로드 및 통계 계산 성공."); print(f" -> DC 오프셋 값들: {unique_dc_offsets}")
except FileNotFoundError: print(f"!!! 오류: 파일 '{FILENAME}'을(를) 찾을 수 없습니다."); exit()
except ValueError as ve: print(f"!!! 데이터 처리 오류: {ve}"); exit()
except Exception as e: print(f"!!! 오류: 파일을 읽거나 처리하는 중 에러 발생 - {e}"); exit()

# =============================================================================
# 3. Result Visualization (Single Color + Legend (No Box) + Style Adjustments + English Labels + Log Y Ciss)
# =============================================================================
if len(unique_dc_offsets) > 0:
    # --- Define Color List (Same as before) ---
    colors = plt.cm.get_cmap('tab10').colors 

    # --- Prepare Figures ---
    fig_ciss, ax_ciss = plt.subplots(figsize=(12, 8))
    fig_phase, ax_phase = plt.subplots(figsize=(12, 8))

    # --- Separate and Plot Data for Each DC Offset ---
    for i, dc_offset_val in enumerate(unique_dc_offsets): 
        data_for_plot = summary_df[np.isclose(summary_df[dc_col], dc_offset_val)]
        if data_for_plot.empty: continue

        freqs_plot = data_for_plot[freq_col].values
        ciss_plot = data_for_plot['mean_ciss'].values * 1e12 # Convert to pF
        ciss_err_raw = data_for_plot['sem_ciss'].values * 1e12 # Convert to pF
        phase_plot = data_for_plot['mean_phase'].values
        phase_err_raw = data_for_plot['sem_phase'].values

        # Handle NaN/negative errors for errorbar compatibility
        ciss_err = np.nan_to_num(ciss_err_raw, nan=0.0); ciss_err[ciss_err < 0] = 0.0
        phase_err = np.nan_to_num(phase_err_raw, nan=0.0); phase_err[phase_err < 0] = 0.0

        # Get color for this DC offset
        color = colors[i % len(colors)] 

        # --- Plot Ciss ---
        # [Modified] Use MARKER_SIZE, CAP_SIZE variables
        ax_ciss.errorbar(freqs_plot, ciss_plot, yerr=ciss_err, fmt='o-', 
                         capsize=CAP_SIZE, color=color, markersize=MARKER_SIZE, 
                         label=f'{dc_offset_val:.1f}V') # Label for legend

        # --- Plot Phase ---
        # [Modified] Use MARKER_SIZE, CAP_SIZE variables
        ax_phase.errorbar(freqs_plot, phase_plot, yerr=phase_err, fmt='o-', 
                          capsize=CAP_SIZE, color=color, markersize=MARKER_SIZE, 
                          label=f'DC={dc_offset_val:.1f}V') # Label for legend

    # --- Ciss Plot Settings ---
    # [Modified] English labels
    ax_ciss.set_xlabel('Frequency [Hz]', fontsize=30) 
    ax_ciss.set_ylabel('${C_{iss}}$ [pF]', fontsize=30)
    ax_ciss.set_xscale('log') 
    # [Added] Set y-axis to log scale
    ax_ciss.set_yscale('log') 
    ax_ciss.grid(True, which='both', linestyle='--')
    # [Modified] Add legend with no frame (box)
    ax_ciss.legend(fontsize=LEGEND_FONT_SIZE, title='DC Offset', title_fontsize=LEGEND_FONT_SIZE+1, frameon=False) 
    ax_ciss.tick_params(axis='both', which='major', labelsize=24) # 숫자 크기를 14로 설정
    fig_ciss.tight_layout()
    # plt.savefig(f"PLOT_Ciss_{MOSFET_MODEL_NAME}_raw_avg_en.png") # Optional: Save figure

    # --- Phase Plot Settings ---
    # [Modified] English labels, Raw string for LaTeX
    ax_phase.set_xlabel('Frequency [Hz]', fontsize=30) 
    ax_phase.set_ylabel(r'${C_{iss}}$ Impedance Phase [°]', fontsize=30) 
    ax_phase.set_xscale('log') 
    # Y-axis remains linear
    ax_phase.grid(True, which='both', linestyle='--')
    # [Modified] Add legend with no frame (box)
    ax_phase.tick_params(axis='both', which='major', labelsize=24) # 숫자 크기를 14로 설정
    fig_phase.tight_layout()
    # plt.savefig(f"PLOT_ImpedancePhase_{MOSFET_MODEL_NAME}_raw_avg_en.png") # Optional: Save figure

    plt.show()

else:
    # [Modified] English error message
    print("!!! Error: No valid data found or processed.")