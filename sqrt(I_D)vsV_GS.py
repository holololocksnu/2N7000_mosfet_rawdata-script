import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import csv # [추가] CSV 파일 저장을 위해 임포트
from scipy.signal import savgol_filter # [추가] Sqrt(I_D) 스무딩용
import matplotlib.lines as mlines  # [추가] 범례 생성을 위해 임포트
# =============================================================================
# 1. 사용자 설정
# =============================================================================
filename = "YOUR_DATA_FILE2.csv"
MOSFET_MODEL_NAME = "2N7H000"
# V_TH_MARGIN = 0.2 # (이 그래프에서는 사용되지 않음)

# [추가] Savitzky-Golay 필터 설정 (Sqrt(I_D) 스무딩용)
SAVGOL_WINDOW = 31   # (데이터 포인트 수보다 작아야 함, 홀수)
SAVGOL_ORDER = 3   # (3차)


# =============================================================================
# 2. 피팅 모델 함수 정의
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

# [추가] V_th 추출을 위한 선형 모델
def model_linear(x, m, c):
    """ y = m*x + c 1차 함수 """
    return m * x + c

# =============================================================================
# 3. 데이터 불러오기
# =============================================================================
try:
    data = np.loadtxt(filename, delimiter=',', skiprows=1)
    v_gs_data, v_ds_data, id_mean_data = data[:, 0], data[:, 1], data[:, 2]

    # [수정] 표준 오차 로드 부분 주석 처리
    # try:
    #     id_std_data = data[:, 3]
    #     print(" -> Info: Loaded 4th column as error data (id_std_data).")
    # except IndexError:
    #     print("!!! Warning: Error data (4th column) not found. Plotting without error bars (std=0).")
    #     id_std_data = np.zeros_like(id_mean_data) # 오차막대가 0으로 표시됨

    # v_gs_unique = np.unique(v_gs_data) # (이 그래프에서는 v_ds_unique를 사용)
    v_ds_unique = np.unique(v_ds_data) # <-- [신규] V_DS 값을 기준으로 루프 실행
    

    # [추가] V_DS = 0V 일 때의 평균 I_D를 오프셋으로 계산
    ID_OFFSET = 0.0
    offset_mask = np.isclose(v_ds_data, 0.0)
    if np.any(offset_mask):
        ID_OFFSET = np.mean(id_mean_data[offset_mask])
        print(f" -> Info: Calculated I_D Offset (at V_DS=0V) = {ID_OFFSET:.6f} A")
    else:
        print("!!! Warning: V_DS = 0V data not found. Proceeding without offset correction.")

    
    print(f"Data loaded. Plotting {len(v_ds_unique)-1} transfer curves (excluding V_DS=0V).") # [수정] 출력 메시지

    # [추가] V_th 결과를 저장할 리스트
    vth_results_to_save = []


    # =============================================================================
    # 5. 최종 결과 시각화 (Sqrt(I_D) vs V_GS) - [V_th Fit 수정됨]
    # =============================================================================
    plt.figure(figsize=(12, 8))
    
    # [수정] ax -> ax1 (왼쪽 Y축: Sqrt(I_D))
    ax1 = plt.gca()
    # [수정] ax2 (오른쪽 Y축: Fitted Line)
    ax2 = ax1.twinx()

    # [수정] 컬러맵 기준을 V_DS로 변경
    if len(v_ds_unique) > 1: # [수정] 0V 제외 후 1개 이상 있을 때
        # [포맷 적용] V_DS 코드와 동일한 컬러맵 및 범위 설정
        cmap = plt.cm.gist_heat_r
        # [포맷 수정] 사용자가 제공한 코드의 norm 범위 적용
        # [수정] 0V 제외한 데이터로 min 값 설정
        norm = plt.Normalize(vmin=min(v_ds_unique[v_ds_unique > 0])-3, vmax=max(v_ds_unique)+0.3) 
    else:
        # (V_DS 코드의 else 부분은 coolwarm이었으나, 일관성을 위해 gist_heat_r로 통일)
        cmap = plt.cm.gist_heat_r
        norm = plt.Normalize(vmin=0, vmax=1)

    # [수정] V_DS 값을 기준으로 루프 실행
    for v_ds_val in v_ds_unique: 
        
        # <<<--- [수정] V_DS가 0V이면 건너뛰기 ---<<<
        if np.isclose(v_ds_val, 0.0): 
            continue
        # <<<------------------------------------<<<

        # [수정] V_DS 값으로 마스크 생성
        mask = np.isclose(v_ds_data, v_ds_val)
        
        # [수정] X축: V_GS, Y축: I_D
        vgs_plot_subset = v_gs_data[mask]
        ids_mean_plot_subset = id_mean_data[mask]
        # ids_std_plot_subset = id_std_data[mask] # [수정] 주석 처리
        
        # [신규] V_GS 기준으로 데이터 정렬 (선이 꼬이지 않게)
        sort_indices = np.argsort(vgs_plot_subset)
        vgs_plot_subset = vgs_plot_subset[sort_indices]
        ids_mean_plot_subset = ids_mean_plot_subset[sort_indices]
        # ids_std_plot_subset = ids_std_plot_subset[sort_indices] # [수정] 주석 처리
        
        
        # [추가] 오프셋 보정
        ids_mean_plot_subset = ids_mean_plot_subset - ID_OFFSET
        # [수정] 0 클리핑 제거 (절댓값을 씌울 것이므로)
        # ids_mean_plot_subset[ids_mean_plot_subset < 0] = 0

        

        # [수정] V_th 추출을 위한 선형 피팅 로직 (Sqrt(I_D) 기울기 기준)
        
        # [수정] 1. 절댓값 후 Sqrt(I_D) 계산
        sqrt_ids = np.sqrt(np.abs(ids_mean_plot_subset))
        
        # [수정] 2. Sqrt(I_D)의 오차 막대 계산 (주석 처리)
        # sqrt_ids_std = np.where(sqrt_ids > 1e-9, ids_std_plot_subset / (2 * sqrt_ids), 0)

        # 3. 선형 영역 정의를 위한 Sqrt(I_D) 스무딩 및 미분
        g_sqrt_smooth = np.full_like(vgs_plot_subset, np.nan)
        g_sqrt_max_idx = -1
        g_sqrt_max_value = np.nan
        
        # 필터 윈도우보다 데이터가 많아야 함
        if len(vgs_plot_subset) > SAVGOL_WINDOW:
            try:
                # 3.1 Sqrt(I_D) 스무딩
                sqrt_ids_smooth = savgol_filter(
                    sqrt_ids,
                    window_length=SAVGOL_WINDOW,
                    polyorder=SAVGOL_ORDER
                )
                
                vgs_step = np.mean(np.diff(vgs_plot_subset))
                if vgs_step > 0:
                    # 3.2 스무딩된 Sqrt(I_D)를 미분 (g_sqrt_smooth)
                    g_sqrt_smooth = np.gradient(sqrt_ids_smooth, vgs_step)
                    g_sqrt_max_idx = np.argmax(g_sqrt_smooth)
                    g_sqrt_max_value = g_sqrt_smooth[g_sqrt_max_idx]
                else:
                    print(f"Warning: V_GS step is zero for V_DS={v_ds_val:.2f}V.")
            except Exception as e:
                print(f"Warning: g_sqrt calculation failed for V_DS={v_ds_val:.2f}V. {e}")
                pass # g_sqrt 계산 실패

        
        # 4. 피팅 및 V_th 계산
        fitted_line = np.full_like(vgs_plot_subset, np.nan) # 실패 대비 NaN으로 초기화
        v_th_extracted = np.nan
        
        try:
            # g_sqrt 계산이 성공했고 (NaN이 아님), 피크가 0이 아닐 때
            if not np.isnan(g_sqrt_max_value) and g_sqrt_max_value > 1e-9:
                
                # 4.1. 상한선: g_sqrt가 최대인 지점의 인덱스
                upper_bound_idx = g_sqrt_max_idx
                
                # 4.2. 하한선: g_sqrt가 70%가 되는 지점 (피크 왼쪽에서 탐색)
                try:
                    lower_bound_idx = np.where(g_sqrt_smooth[:upper_bound_idx+1] > g_sqrt_max_value * 0.7)[0][0]
                except (IndexError, TypeError):
                    lower_bound_idx = 0 # 못찾으면 0부터 시작

                # 4.3. 마스크 생성
                linear_mask = np.zeros_like(vgs_plot_subset, dtype=bool)
                linear_mask[lower_bound_idx : upper_bound_idx + 1] = True # 상한선 포함
                
                if np.sum(linear_mask) >= 3: # 피팅을 위해 최소 3개 포인트
                    # 4.4. 선형 피팅 실행 (원본 sqrt_ids 사용)
                    popt, _ = curve_fit(model_linear, vgs_plot_subset[linear_mask], sqrt_ids[linear_mask])
                    m_fit, c_fit = popt
                    
                    if m_fit != 0:
                        v_th_extracted = -c_fit / m_fit
                    
                    # 4.5. 그래프용 전체 외삽 직선 계산
                    fitted_line = model_linear(vgs_plot_subset, m_fit, c_fit)
                else:
                    print(f"Warning: Linear region (Sqrt Method) not found for V_DS={v_ds_val:.2f}V.")
            else:
                 # V_DS=0V는 이미 건너뛰었으므로, 이 메시지가 뜬다면 다른 이유임
                 print(f"Warning: g_sqrt calc failed or zero for V_DS={v_ds_val:.2f}V. Vth fit skipped.")
        
        except Exception as e:
            print(f"Warning: V_th fit failed for V_DS={v_ds_val:.2f}V. {e}")
            pass # v_th_extracted, fitted_line은 NaN으로 유지됨

        # [추가] CSV 저장을 위해 결과 추가
        vth_results_to_save.append([v_ds_val, v_th_extracted])

        
        # [수정] 컬러맵 기준을 v_ds_val로 변경
        current_color = cmap(norm(v_ds_val))
        
        # [수정] Sqrt(I_D) 플롯 (ax1) - errorbar -> plot
        ax1.plot(
            vgs_plot_subset, sqrt_ids, # Y = sqrt_ids (보정된 데이터)
            '-o',            
            markersize=1,          # [포맷 적용] V_DS 코드의 markersize=1
            color=current_color,    
            linewidth=1,           # [수정] elinewidth -> linewidth
            label=f'Sqrt(I_D) @ V_DS={v_ds_val:.2f}V' # 이 라벨은 어차피 표시 안됨
        )
        
        # [수정] Fitted Line 플롯 (ax2)
        # (피팅된 라인의 0 미만 값은 그리지 않음)
        fitted_line_plot = fitted_line.copy()
        fitted_line_plot[fitted_line_plot < 0] = np.nan 
        
        ax2.plot(vgs_plot_subset, fitted_line_plot, 
                 '--', color=current_color, alpha=0.5, linewidth=2, # [포맷 적용] alpha=0.5
                 label=f'Fit @ V_DS={v_ds_val:.2f}V') # 이 라벨도 표시 안됨

        
        # <<<--- [사용자 요청 코드 추가 시작] ---<<<
        # V_th (x-절편) 위치에 파란색 'x' 마커 표시
        if not np.isnan(v_th_extracted):
            ax1.plot(v_th_extracted, 0, 
                     'x',              # 마커 스타일 'x'
                     color='blue',     # 색상 'blue'
                     markersize=8,     # 마커 크기
                     markeredgewidth=2) # 마커 선 굵기
        # <<<--- [사용자 요청 코드 추가 끝] ---<<<

        
        # [수정] 텍스트 라벨을 Sqrt(I_D) 최대값 위치에 V_DS 값으로 표시
        x_last = vgs_plot_subset[-1]
        y_last = sqrt_ids[-1] # Y 위치 기준 Sqrt(I_D)
        # [포맷 적용] V_DS 코드와 동일한 텍스트 설정
        ax1.text(x_last + 0.03, y_last, # x 위치 +0.03
                 f'  {v_ds_val:.1f} V', # 라벨 내용 (V_DS 코드 형식을 따름)
                 color=current_color, 
                 va='center', # 수직 정렬: 중앙
                 ha='left',   # 수평 정렬: 왼쪽
                 fontsize=10,
                 fontweight='bold')


    # [수정] 제목 및 X축 라벨 변경 (ax1)
    #ax1.set_title(f'{MOSFET_MODEL_NAME} - $V_{{th}}$ Extraction ($\sqrt{{I_D}}$ vs $V_{{GS}}$)', fontsize=20) 
    ax1.set_xlabel('Gate-Source Voltage ($V_{GS}$) [V]', fontsize=30)
    
    # [수정] Sqrt(I_D) (왼쪽 Y축) 라벨 (ax1)
    ax1.set_ylabel('$\sqrt{|I_D - I_{offset}|}$ [$\sqrt{A}$]', fontsize=30, color='black') # [수정] Y라벨 변경
    
    # [수정] Linear Fit (오른쪽 Y축) 라벨 (ax2)
    #ax2.set_ylabel('Linear Fit Extrapolation [$\sqrt{A}$]', fontsize=20, color='black') # 색상 명시
    
    
    # [포맷 적용] V_DS 코드와 동일한 그리드 설정 (ax1)
    ax1.grid(True, which='both', linestyle='--', linewidth=1.2)

    # (범례 삭제는 그대로 유지)

    # [수정] Ylim (ax1)
    ax1.set_ylim(bottom=0)
    # [수정] Ylim (ax2)
    ax2.set_ylim(bottom=0)
    
    # [포맷 적용] V_DS 코드와 동일한 틱 파라미터 (ax1)
    ax1.tick_params(axis='both', which='major', labelsize=24)
    
    # [수정] g_m -> Linear Fit 축 틱 파라미터 (ax2)
    ax2.tick_params(axis='y', right=False, labelright=False)

    
    # [수정] V_DS 텍스트 라벨이 잘 보일 수 있도록 X축 우측 여유 공간 확보 (ax1)
    current_xlim = ax1.get_xlim()
    # [포맷 적용] V_DS 코드와 동일한 X축 여유 공간
    ax1.set_xlim(right=current_xlim[1] * 1.05) 
    # [포맷 적용] V_DS 코드와 동일한 X축 여유 공간
    ax1.set_xlim(right=current_xlim[1] * 1.05) 

# 1. 범례에 표시할 가상의 선(핸들)을 생성합니다.
    # (색상은 'black'이나 'gray'처럼 중립적인 색을 사용하는 것이 일반적입니다.)
# [포맷 적용] V_DS 코드와 동일한 X축 여유 공간
    ax1.set_xlim(right=current_xlim[1] * 1.05)    
    # I_D (데이터)를 위한 핸들: 실선, 'o' 마커
    data_handle = mlines.Line2D([], [], 
                                color='black', 
                                marker='o', 
                                linestyle='-', 
                                markersize=5, 
                                label='Measured Data ($I_D$)')
    
    # g_m (전달 컨덕턴스)을 위한 핸들: 점선
    gm_handle = mlines.Line2D([], [], 
                              color='black', 
                              linestyle='--', 
                              alpha=0.7,  # 실제 그래프와 비슷하게 투명도 적용
                              linewidth=2, 
                              label='Linear Fit')

    # 2. ax1 (왼쪽 축)을 기준으로 범례를 추가합니다.
    ax1.legend(handles=[data_handle, gm_handle], # 위에서 만든 핸들 사용
               loc='upper left',    # 위치: 좌측 상단
               frameon=False,       # [요청] 사각형 테두리(frame) 제거
               fontsize=30)         # 폰트 크기
    plt.tight_layout() # 레이아웃 최적화
    plt.show()
    
    
    # [추가] CSV 파일로 V_th 결과 저장
    csv_filename = "v_th_results.csv"
    with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['V_DS (V)', 'V_th_extracted_sqrt_method (V)']) # 헤더
        writer.writerows(vth_results_to_save) # 데이터
        
    print(f"--- V_th 결과가 {csv_filename} 파일로 저장되었습니다. ---")


except FileNotFoundError:
    print(f"!!! ERROR: File '{filename}' not found.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")