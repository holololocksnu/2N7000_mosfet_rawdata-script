import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib.lines as mlines  # [추가] 범례 생성을 위해 임포트
# =============================================================================
# 1. 사용자 설정
# =============================================================================
filename = "YOUR_DATA_FILE2.csv"
MOSFET_MODEL_NAME = "2N7H000"
V_TH_MARGIN = 0.2

# [수정] 사용자가 V_th 값을 직접 지정 (요청하신 1.45V)
V_TH_GLOBAL = 1.45
# [추가] 저장할 CSV 파일 이름
FIT_RESULTS_FILENAME = "진짜fit_results.csv"

# =============================================================================
# 2. 피팅 모델 함수 정의 (원본과 동일)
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
# 3. 데이터 불러오기 및 전체 피팅 실행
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

    v_gs_unique = np.unique(v_gs_data)

    # --- [수정] 사전 분석: V_th 확정 (사용자 지정 값 사용) ---
    print("="*60)
    print(f"Pre-Analysis: Using user-defined Global V_th: {V_TH_GLOBAL:.4f} V")
    print("="*60)
    
    # --- [수정] 기존 사전 분석 블록은 주석 처리 ---
    # print("="*60)
    # print("Pre-Analysis: Determining Global Threshold Voltage (V_th)...")
    # ... (V_TH_GLOBAL 자동 계산 로직) ...
    # print("="*60)

    final_params, plotting_results = [], {}
    boundary_points = []
    results_for_csv = [] # [추가] CSV 저장을 위한 리스트

    print(f"Starting Intelligent Fit for strong inversion curves (V_GS > V_th + {V_TH_MARGIN}V)...")
    print("="*60)

    for v_gs_val in v_gs_unique:
        print(f"\n--- Analyzing Curve for V_GS = {v_gs_val:.2f}V ---")
        
        # [추가] CSV 저장용 변수 초기화 (기본값 NaN)
        v_break_csv = np.nan
        i_break_csv = np.nan
        nrmse_csv = np.nan
        kn_csv = np.nan      # [수정] k_n (kn_ext) 값 저장을 위해 추가
        lambda_csv = np.nan # [수정] lambda (lambda_ext) 값 저장을 위해 추가

        if v_gs_val < V_TH_GLOBAL + V_TH_MARGIN:
            print(f"   -> Skipping: V_GS is not sufficiently above V_th (V_th + margin = {V_TH_GLOBAL + V_TH_MARGIN:.2f}V).")
            # [수정] k_n, lambda 추가
            results_for_csv.append([v_gs_val, v_break_csv, i_break_csv, nrmse_csv, kn_csv, lambda_csv]) 
            continue

        mask = np.isclose(v_gs_data, v_gs_val)
        vds_subset, ids_subset = v_ds_data[mask], id_mean_data[mask]

        if len(vds_subset) < 6:
            print("   -> Skipping: Not enough data points.")
            # [수정] k_n, lambda 추가
            results_for_csv.append([v_gs_val, v_break_csv, i_break_csv, nrmse_csv, kn_csv, lambda_csv]) 
            continue

        # (이하 피팅 로직 원본과 동일)
        sse_A, popt_A = np.inf, None
        try:
            half_idx = len(vds_subset) // 2
            m_guess = (ids_subset[-1] - ids_subset[half_idx]) / (vds_subset[-1] - vds_subset[half_idx]) if (vds_subset[-1] - vds_subset[half_idx]) != 0 else 0
            p0_A = [np.median(vds_subset), m_guess, ids_subset[-1] - m_guess * vds_subset[-1], -0.01]
            bounds_A = ([vds_subset[1], -np.inf, -np.inf, -np.inf], [vds_subset[-2], np.inf, np.inf, 0])
            popt_A, _ = curve_fit(model_tangent_piecewise, vds_subset, ids_subset, p0=p0_A, bounds=bounds_A, maxfev=10000)
            sse_A = np.sum((ids_subset - model_tangent_piecewise(vds_subset, *popt_A))**2)
        except Exception: pass

        sse_quad_only, popt_quad_only = np.inf, None
        try:
            popt_q_only, _ = curve_fit(model_quadratic, vds_subset, ids_subset, bounds=([-np.inf, 0, -np.inf], [0, np.inf, np.inf]))
            if (-popt_q_only[1] / (2 * popt_q_only[0])) >= np.max(vds_subset):
                sse_quad_only = np.sum((ids_subset - model_quadratic(vds_subset, *popt_q_only))**2)
                popt_quad_only = popt_q_only
        except RuntimeError: pass

        best_model_name, kn_ext, lambda_ext = "None", np.nan, np.nan
        v_break_point = np.nan # [추가] 경계점 V_DS
        i_break_point = np.nan # [추가] 경계점 I_D

        if sse_A < sse_quad_only and sse_A != np.inf:
            best_model_name = "Tangent Piecewise"
            v_break, m, c_lin, a = popt_A
            b = m - 2 * a * v_break
            if a != 0: kn_ext = -2 * a
            if kn_ext > 0:
                id_sat_const = 0.5 * kn_ext * (v_gs_val - V_TH_GLOBAL)**2
                if id_sat_const > 1e-9: lambda_ext = m / id_sat_const
            plotting_results[v_gs_val] = {'model': best_model_name, 'popt': popt_A}

            # [추가] 성공한 Tangent 모델의 경계점 V, I 값을 저장
            v_break_point = v_break
            i_break_point = model_tangent_piecewise(v_break_point, *popt_A)
            boundary_points.append([v_break_point, i_break_point])
            
            # [추가] CSV 저장용 값 할당
            v_break_csv = v_break_point
            i_break_csv = i_break_point

        elif popt_quad_only is not None:
            best_model_name = "Single Quadratic"
            a, b, c = popt_quad_only
            if a != 0: kn_ext = -2 * a
            lambda_ext = np.nan
            plotting_results[v_gs_val] = {'model': best_model_name, 'popt': popt_quad_only}
            # (v_break_csv, i_break_csv는 NaN으로 유지됨)

        if best_model_name != "None":
            id_fit = model_tangent_piecewise(vds_subset, *popt_A) if best_model_name == "Tangent Piecewise" else model_quadratic(vds_subset, *popt_quad_only)
            nrmse = 100 * np.sqrt(np.mean((ids_subset - id_fit)**2)) / np.mean(ids_subset)
            
            nrmse_csv = nrmse # [추가] CSV 저장용 오차율 할당
            kn_csv = kn_ext           # [수정] CSV 저장용 k_n 할당
            lambda_csv = lambda_ext   # [수정] CSV 저장용 lambda 할당
            
            print(f"   -> Best Fit Model: {best_model_name} (Error: {nrmse:.2f}%)")
            print(f"   -> Extracted Params: k_n={kn_ext:.4f}, λ={lambda_ext:.4f}")
            if not np.isnan(kn_ext): final_params.append([kn_ext, lambda_ext])
        else:
            print("   -> Fit Failed for this curve.")
            # (v_break_csv, i_break_csv, nrmse_csv, kn_csv, lambda_csv 모두 NaN으로 유지됨)

        # [수정] k_n, lambda 추가
        results_for_csv.append([v_gs_val, v_break_csv, i_break_csv, nrmse_csv, kn_csv, lambda_csv])

    # =============================================================================
    # 4. 최종 결과 요약
    # =============================================================================
    print("\n" + "="*60)
    print("Overall Average Physical Parameters from Strong Inversion Curves")
    print("="*60)

    print(f"   - Global V_th (User-Defined)       : {V_TH_GLOBAL:.4f} V") # [수정] 라벨 변경
    avg_kn, avg_lambda = np.nan, np.nan
    if final_params:
        params_array = np.array(final_params)
        avg_kn = np.nanmean(params_array[:, 0])
        avg_lambda = np.nanmean(params_array[:, 1])
        print(f"   - Average k_n                   : {avg_kn:.4f} A/V^2")
        print(f"   - Average λ                     : {avg_lambda:.4f} 1/V")
    else:
        print("   -> No successful fits to average.")
    print("="*60)
    
    # =============================================================================
    # [추가] 4.5. 피팅 경계점 및 오차 CSV 파일로 저장
    # =============================================================================
    try:
        # [수정] 헤더에 k_n, lambda 추가
        header = "V_GS (V),V_break (V),I_break (A),NRMSE (%),k_n (A/V^2),lambda (1/V)"
        # np.savetxt는 주석 기호(#)를 기본으로 추가하므로 comments=''로 제거
        np.savetxt(FIT_RESULTS_FILENAME, 
                   np.array(results_for_csv), 
                   delimiter=",", 
                   header=header, 
                   fmt="%.6e", 
                   comments='')
        print(f"\nSuccessfully saved fit results to '{FIT_RESULTS_FILENAME}'")
        print("="*60)
    except Exception as e:
        print(f"\n!!! Warning: Failed to save fit results to CSV. {e}")
        print("="*60)


    # =============================================================================
    # 5. 최종 결과 시각화 (원본과 동일)
    # =============================================================================
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # [수정] 1. 점진적 색상(colormap) 설정을 위해 유효한 V_GS 값들만 필터링
    strong_vgs_values = [v for v in v_gs_unique if v >= V_TH_GLOBAL + V_TH_MARGIN]
    if strong_vgs_values:
        # [수정] 1. 컬러맵을 'plasma'에서 'coolwarm' (Blue -> Red)으로 변경
        cmap = plt.cm.gist_heat_r
        norm = plt.Normalize(vmin=min(strong_vgs_values)-0.9, vmax=max(strong_vgs_values)+0.3)
    else:
        # 유효한 V_GS가 없을 경우를 대비한 기본값
        # [수정] 1. 컬러맵을 'plasma'에서 'coolwarm' (Blue -> Red)으로 변경
        cmap = plt.cm.coolwarm
        norm = plt.Normalize(vmin=0, vmax=1)


    for v_gs_val in v_gs_unique:
        mask = np.isclose(v_gs_data, v_gs_val)
        
        # [수정] 2. 오차막대 표시를 위해 subset 데이터 준비
        vds_plot_subset = v_ds_data[mask]
        ids_mean_plot_subset = id_mean_data[mask]
        ids_std_plot_subset = id_std_data[mask]

        if v_gs_val < V_TH_GLOBAL + V_TH_MARGIN:
            # [수정] 2. 오차막대 표시 / 3. 회색 점들 사이를 잇도록 fmt 변경
            ax.errorbar(vds_plot_subset, ids_mean_plot_subset * 1000, 
                        yerr=ids_std_plot_subset * 1000,
                        fmt='-o', markersize=3, color='lightgray', 
                        ecolor='lightgray', capsize=3, elinewidth=1,
                        label=f'V_GS={v_gs_val:.2f}V (Skipped)') # 이 라벨은 어차피 표시 안됨
        else:
            # [수정] 1. 점진적 색상 적용
            current_color = cmap(norm(v_gs_val))
            
            # [수정] 2. 오차막대 표시 (fmt='-o'로 점 잇기, markersize 작게)
            line, caps, bars = ax.errorbar(
                vds_plot_subset, ids_mean_plot_subset * 1000,
                yerr=ids_std_plot_subset * 1000,
                fmt='-o', 
                markersize=3, 
                color=current_color, 
                ecolor=current_color, 
                elinewidth=1,
                capsize=5,
                label=f'V_GS={v_gs_val:.2f}V' # 이 라벨도 어차피 표시 안됨
            )
            
            if v_gs_val in plotting_results:
                result = plotting_results[v_gs_val]
                model_name, popt = result['model'], result['popt']
                v_ds_smooth = np.linspace(np.min(vds_plot_subset), np.max(vds_plot_subset), 100)
                id_fit_smooth = model_tangent_piecewise(v_ds_smooth, *popt) if model_name == "Tangent Piecewise" else model_quadratic(v_ds_smooth, *popt)
                
                # [수정] 2. 피팅 라인을 'lightgray'로 변경
                ax.plot(v_ds_smooth, id_fit_smooth * 1000, '--', color='gray', linewidth=2)

                # [그래프 추가] 경계점을 검은색 점으로 표시
                if model_name == "Tangent Piecewise":
                    v_break_current_curve = popt[0]
                    i_break_current_curve = model_tangent_piecewise(v_break_current_curve, *popt)
                    ax.plot(v_break_current_curve, i_break_current_curve * 1000, 'x', color='blue', markersize=8, fillstyle='none', mew=2) # 검은색 테두리 원
            
            # [추가] 1. 그래프 오른쪽 끝에 V_GS 값 표시 (사각형 바깥쪽)
            x_last = vds_plot_subset[-1]
            y_last = ids_mean_plot_subset[-1] * 1000
            ax.text(x_last+0.03, y_last, f'  {v_gs_val:.2f} V', 
                    color=current_color, 
                    va='center', # 수직 정렬: 중앙
                    ha='left',  # 수평 정렬: 왼쪽 (텍스트가 점 오른쪽으로 그려짐)
                    fontsize=10,
                    fontweight='bold')


    #ax.set_title(f'MOSFET Output Characteristics ($I_D$ vs $V_{{DS}}$)', fontsize=20) # 제목 수정
    ax.set_xlabel('Drain-Source Voltage ($V_{DS}$) [V]', fontsize=30)
    ax.set_ylabel('Drain Current ($I_D$) [mA]', fontsize=30)
    ax.grid(True, which='both', linestyle='--', linewidth=1.2)

    # [수정] 1. 기존 범례(legend) 삭제
    # handles, labels = ax.get_legend_handles_labels()
    # unique_labels = dict(zip(labels, handles))
    # ax.legend(unique_labels.values(), unique_labels.keys(), fontsize=8, ncol=2)

    ax.set_ylim(bottom=0)
    ax.tick_params(axis='both', which='major', labelsize=24)
    # [추가] 1. V_GS 텍스트 라벨이 잘 보일 수 있도록 X축 우측 여유 공간 확보
    current_xlim = ax.get_xlim()
    ax.set_xlim(right=current_xlim[1] * 1.05) # 오른쪽으로 10% 여유 공간 추가

    gm_handle = mlines.Line2D([], [], 
                              color='black', 
                              linestyle='--', 
                              alpha=0.7, # 실제 그래프와 비슷하게 투명도 적용
                              linewidth=2, 
                              label='Fit')

    # 2. ax1 (왼쪽 축)을 기준으로 범례를 추가합니다.
    ax.legend(handles=[gm_handle], # 위에서 만든 핸들 사용
               loc='upper left', # 위치: 좌측 상단
               frameon=False,  # [요청] 사각형 테두리(frame) 제거
               fontsize=30)  # 폰트 크기
    plt.tight_layout() # 레이아웃 최적화
    plt.show()


except FileNotFoundError:
    print(f"!!! ERROR: File '{filename}' not found.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")