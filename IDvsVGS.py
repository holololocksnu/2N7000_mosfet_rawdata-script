import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
# [수정] find_peaks 임포트 추가
from scipy.signal import savgol_filter, find_peaks
import matplotlib.lines as mlines  # [추가] 범례 생성을 위해 임포트

# =============================================================================
# 1. 사용자 설정
# =============================================================================
filename = "YOUR_DATA_FILE2.csv"
MOSFET_MODEL_NAME = "2N7H000"

# [추가] 저장할 gm 최댓값 CSV 파일 이름
GM_MAX_FILENAME = "gm_max_results.csv" 

# [추가] Savitzky-Golay 필터 설정 (3차 다항식)
SAVGOL_WINDOW = 31   # (데이터 포인트 수보다 작아야 함, 홀수)
SAVGOL_ORDER = 3   # (사용자가 요청한 3차)


# =============================================================================
# 2. 피팅 모델 함수 정의 (이 그래프에서는 사용되지 않음)
# =============================================================================
# --- 사전 분석용 모델 ---
def model_transfer_with_offset(v_gs, v_th, kn, i_offset):
    id_calc = 0.5 * kn * (v_gs - v_th)**2
    return np.where(v_gs > v_th, id_calc, 0) + i_offset

# --- 메인 분석용 모델 ---
def model_quadratic(x, a, b, c):
    return a * x**2 + b * x + c

def model_tangent_piecewise(v_ds, v_break, m, c_lin, a):
    b_quad = m - 2 * a * v_break
    c_quad = c_lin + a * v_break**2
    return np.piecewise(v_ds, [v_ds < v_break], [
        lambda x: a * x**2 + b_quad * x + c_quad,
        lambda x: m * x + c_lin
    ])

# 경계점 피팅용 모델 (이전과 동일)
def model_boundary_locus(v_ds_sat, kn):
    return 0.5 * kn * v_ds_sat**2

# =============================================================================
# 3. 데이터 불러오기
# =============================================================================
try:
    data = np.loadtxt(filename, delimiter=',', skiprows=1)
    v_gs_data, v_ds_data, id_mean_data = data[:, 0], data[:, 1], data[:, 2]

    # [수정] 2. 오차막대를 표시하기 위해 4번째 열(표준편차/오차)을 불러옵니다.
    # (파일에 오차 데이터가 4번째 열에 있다고 가정)
    try:
        id_std_data = data[:, 3]
        print(" -> Info: Loaded 4th column as error data (id_std_data).")
    except IndexError:
        print("!!! Warning: Error data (4th column) not found. Plotting without error bars (std=0).")
        id_std_data = np.zeros_like(id_mean_data) # 오차막대가 0으로 표시됨

    # v_gs_unique = np.unique(v_gs_data) # (이 그래프에서는 v_ds_unique를 사용)
    v_ds_unique = np.unique(v_ds_data) # <-- [신규] V_DS 값을 기준으로 루프 실행
    
    print(f"Data loaded. Plotting {len(v_ds_unique)} transfer curves.")

    # =============================================================================
    # 5. 최종 결과 시각화 (I_D vs V_GS) - [g_m 추가됨]
    # =============================================================================
    plt.figure(figsize=(12, 8))
    
    # [수정] ax -> ax1 (왼쪽 Y축: I_D)
    ax1 = plt.gca()
    # [추가] ax2 (오른쪽 Y축: g_m)
    ax2 = ax1.twinx()

    # [수정] 컬러맵 기준을 V_DS로 변경
    if len(v_ds_unique) > 0:
        # [포맷 적용] V_DS 코드와 동일한 컬러맵 및 범위 설정
        cmap = plt.cm.gist_heat_r
        norm = plt.Normalize(vmin=min(v_ds_unique)-3, vmax=max(v_ds_unique)+0.3)
    else:
        # (V_DS 코드의 else 부분은 coolwarm이었으나, 일관성을 위해 gist_heat_r로 통일)
        cmap = plt.cm.gist_heat_r
        norm = plt.Normalize(vmin=0, vmax=1)

    # [추가] gm 최댓값 결과를 저장할 리스트
    gm_results_for_csv = []
    
    # [수정] V_DS 값을 기준으로 루프 실행
    for v_ds_val in v_ds_unique:
        
        # [수정] V_DS 값으로 마스크 생성
        mask = np.isclose(v_ds_data, v_ds_val)
        
        # [수정] X축: V_GS, Y축: I_D
        vgs_plot_subset = v_gs_data[mask]
        ids_mean_plot_subset = id_mean_data[mask]
        ids_std_plot_subset = id_std_data[mask]
        
        # [신규] V_GS 기준으로 데이터 정렬 (선이 꼬이지 않게)
        sort_indices = np.argsort(vgs_plot_subset)
        vgs_plot_subset = vgs_plot_subset[sort_indices]
        ids_mean_plot_subset = ids_mean_plot_subset[sort_indices]
        ids_std_plot_subset = ids_std_plot_subset[sort_indices]
        

        # [추가] 3차 Savgol 필터를 이용한 g_m 계산
        
        gm_smooth = np.full_like(vgs_plot_subset, np.nan) # 실패 대비 NaN으로 초기화
        peak_indices = [] # [추가] 극댓값 인덱스 리스트 초기화
        g_m_max_idx = -1  # [추가] 최댓값 인덱스 초기화

        if v_ds_val>0:
            # 필터 윈도우보다 데이터가 많아야 함
            if len(vgs_plot_subset) > SAVGOL_WINDOW:
                try:
                    # V_GS 스텝이 균일하지 않을 수 있으므로 평균 스텝 사용
                    vgs_step = np.mean(np.diff(vgs_plot_subset))
                    if vgs_step > 0:
                        # Savgol 필터로 3차 다항식 피팅 및 1차 미분
                        gm_smooth = savgol_filter(
                            ids_mean_plot_subset,
                            window_length=SAVGOL_WINDOW,
                            polyorder=SAVGOL_ORDER,
                            deriv=1,
                            delta=vgs_step
                        )
                        
                        # [추가] gm 극댓점 찾기 (gm_smooth가 성공적으로 계산된 후에)
                        if v_ds_val>0:
                            peak_indices, _ = find_peaks(gm_smooth)
                        
                        # [추가] gm 최댓값(global max) 인덱스 찾기
                        # NaN 값을 제외하고 최댓값 인덱스를 찾음 (NaN이 있으면 argmax가 예상대로 동작 안 할 수 있음)
                        if not np.all(np.isnan(gm_smooth)):
                            g_m_max_idx = np.nanargmax(gm_smooth)
                        else:
                            g_m_max_idx = -1 # 모두 NaN이면 인덱스 없음
                            
                    else:
                        print(f"Warning: V_GS step is zero for V_DS={v_ds_val:.2f}V.")
                except Exception as e:
                    print(f"Warning: gm calculation failed for V_DS={v_ds_val:.2f}V. {e}")
                    pass # gm_smooth는 NaN으로, peak_indices는 [], g_m_max_idx는 -1로 유지됨
        
        # --- [추가] gm 최댓값 및 해당 V_GS 값을 CSV 저장 리스트에 추가 ---
        if g_m_max_idx != -1: # 계산 성공 및 유효한 인덱스 확인 (NaN 없는 경우)
            v_gs_at_max_gm = vgs_plot_subset[g_m_max_idx]
            max_gm_value = gm_smooth[g_m_max_idx]
            gm_results_for_csv.append([v_ds_val, v_gs_at_max_gm, max_gm_value])
        else: # 계산 실패 또는 최댓값 없음 (v_ds <= 0 포함 또는 all NaN)
            gm_results_for_csv.append([v_ds_val, np.nan, np.nan]) # NaN으로 저장
        # --- [추가] 끝 ---
            
        # [수정] 컬러맵 기준을 v_ds_val로 변경
        current_color = cmap(norm(v_ds_val))
        
        # [수정] I_D 플롯 (ax -> ax1)
        line, caps, bars = ax1.errorbar(
            vgs_plot_subset, ids_mean_plot_subset * 1000, # X = vgs, Y = ids
            yerr=ids_std_plot_subset * 1000,
            fmt='-o',               
            markersize=1,           
            color=current_color,    
            ecolor=current_color,   
            elinewidth=1,
            capsize=2, # [포맷 적용] V_DS 코드와 동일하게 capsize=5
            label=f'I_D @ V_DS={v_ds_val:.2f}V' # 이 라벨은 어차피 표시 안됨
        )
        
        # [추가] g_m 플롯 (ax2)
        # (gm_smooth * 1000 for mA/V), 동일한 색상, 점선
        ax2.plot(vgs_plot_subset, gm_smooth * 1000, 
                 '--', color=current_color, alpha=0.5, linewidth=2,
                 label=f'g_m @ V_DS={v_ds_val:.2f}V') # 이 라벨도 표시 안됨

        # [수정] gm 최댓값 마커 플롯 (최댓값이 유효하고, 극댓값 리스트에도 포함될 경우)
        if g_m_max_idx != -1 and len(peak_indices) > 0 and g_m_max_idx in peak_indices:
            ax2.plot(vgs_plot_subset[g_m_max_idx], gm_smooth[g_m_max_idx] * 1000,
                     'x',         # 마커 스타일 'x'
                     color='blue', # 마커 색상
                     markersize=8,
                     mew=2,       # 마커 굵기 (markeredgewidth)
                     label=f'g_m peak @ V_DS={v_ds_val:.2f}V') # This label won't be shown
        
        
        # [수정] 텍스트 라벨을 V_GS 최대값 위치에 V_DS 값으로 표시 (ax -> ax1)
        if len(vgs_plot_subset) > 0: # 데이터가 있을 때만 텍스트 표시
            x_last = vgs_plot_subset[-1]
            y_last = ids_mean_plot_subset[-1] * 1000
            # [포맷 적용] V_DS 코드와 동일한 텍스트 설정
            ax1.text(x_last + 0.03, y_last, # x 위치 +0.03
                     f'  {v_ds_val:.1f} V', # 라벨 내용 (V_DS 코드 형식을 따름)
                     color=current_color, 
                     va='center', # 수직 정렬: 중앙
                     ha='left',   # 수평 정렬: 왼쪽
                     fontsize=10,
                     fontweight='bold')


    # [수정] 제목 및 X축 라벨 변경 (ax -> ax1)
    #ax1.set_title(f'{MOSFET_MODEL_NAME} - Transfer Characteristics ($I_D$ vs $V_{{GS}}$)', fontsize=20) 
    ax1.set_xlabel('Gate-Source Voltage ($V_{GS}$) [V]', fontsize=30)
    
    # [수정] I_D (왼쪽 Y축) 라벨 (ax -> ax1)
    ax1.set_ylabel('Drain Current ($I_D$) [mA]', fontsize=30, color='black') # 색상 명시
    
    # [추가] g_m (오른쪽 Y축) 라벨
    ax2.set_ylabel('Transconductance ($g_m$) [mA/V]', fontsize=30, color='black') # 색상 명시
    
    
    # [포맷 적용] V_DS 코드와 동일한 그리드 설정 (ax -> ax1)
    ax1.grid(True, which='both', linestyle='--', linewidth=1.2)

    # (범례 삭제는 그대로 유지)
    # handles, labels = ax.get_legend_handles_labels()
    # unique_labels = dict(zip(labels, keys))
    # ax.legend(unique_labels.values(), unique_labels.keys(), fontsize=8, ncol=2)

    # [수정] Ylim (ax -> ax1)
    ax1.set_ylim(bottom=0)
    # [추가] g_m Ylim
    ax2.set_ylim(bottom=0)
    
    # [포맷 적용] V_DS 코드와 동일한 틱 파라미터 (ax -> ax1)
    ax1.tick_params(axis='both', which='major', labelsize=24)
    
    # [추가] g_m 축 틱 파라미터
    ax2.tick_params(axis='y', which='major', labelsize=24, labelcolor='black')

    
    # [수정] V_DS 텍스트 라벨이 잘 보일 수 있도록 X축 우측 여유 공간 확보 (ax -> ax1)
    current_xlim = ax1.get_xlim()
    # [포맷 적용] V_DS 코드와 동일한 X축 여유 공간
    ax1.set_xlim(right=current_xlim[1] * 1.05) 
    
    # =========================================================================
    # [추가] 사용자 정의 범례 생성 (테두리 없음)
    # =========================================================================
    
    # 1. 범례에 표시할 가상의 선(핸들)을 생성합니다.
    data_handle = mlines.Line2D([], [], 
                                color='black', 
                                marker='o', 
                                linestyle='-', 
                                markersize=5, 
                                label='Measured Data ($I_D$)')
    
    gm_handle = mlines.Line2D([], [], 
                              color='black', 
                              linestyle='--', 
                              alpha=0.7,  # 실제 그래프와 비슷하게 투명도 적용
                              linewidth=2, 
                              label='Transconductance ($g_m$)')

    # 2. ax1 (왼쪽 축)을 기준으로 범례를 추가합니다.
    ax1.legend(handles=[data_handle, gm_handle], # 위에서 만든 핸들 사용
               loc='upper left',    # 위치: 좌측 상단
               frameon=False,       # [요청] 사각형 테두리(frame) 제거
               fontsize=30)         # 폰트 크기

    # =============================================================================
    # [추가] gm 최댓값 결과 CSV 파일로 저장
    # =============================================================================
    try:
        header = "V_DS (V),V_GS_at_max_gm (V),Max_gm (A/V)" # 헤더 정의 (단위 A/V)
        np.savetxt(GM_MAX_FILENAME, 
                   np.array(gm_results_for_csv), 
                   delimiter=",", 
                   header=header, 
                   fmt="%.6e", # 과학 표기법 사용, NaN은 'nan'으로 저장됨
                   comments='') # 헤더 앞 # 제거
        print(f"\nSuccessfully saved gm max results to '{GM_MAX_FILENAME}'")
    except Exception as e:
        print(f"\n!!! Warning: Failed to save gm max results to CSV. {e}")
    # =============================================================================
                       
    plt.tight_layout() # 레이아웃 최적화
    plt.show()


except FileNotFoundError:
    print(f"!!! ERROR: File '{filename}' not found.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")