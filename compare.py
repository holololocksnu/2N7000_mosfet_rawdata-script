import numpy as np
import matplotlib.pyplot as plt
# [수정] curve_fit은 피팅을 안 하므로 제거
import matplotlib.lines as mlines  # 범례 생성을 위해 임포트

# =============================================================================
# 1. 사용자 설정
# =============================================================================
# [수정] 두 개의 파일명과, 각 파일에 적용할 색상/라벨을 리스트로 지정
# (첫 번째 파일이 왼쪽(ax1), 두 번째 파일이 오른쪽(ax2) Y축에 그려집니다)
filenames_to_plot = [
    {
        "filename": "드레인저항측정I_D.csv", 
        "color": "red", 
        "label": "Drain I measure"
    },
    {
        "filename": "소스저항측정I_D.csv", 
        "color": "blue", 
        "label": "Source I measure"
    }
]
MOSFET_MODEL_NAME = "2N7H000"
V_TH_MARGIN = 0.2

# [수정] V_th 값은 회색 처리(Skipped) 여부를 결정하는 데 계속 사용됨
V_TH_GLOBAL = 1.45 
# (피팅 관련 변수 제거)

# =============================================================================
# 2. 피팅 모델 함수 정의 (제거)
# =============================================================================
# (피팅 관련 함수 모두 제거)

# =============================================================================
# 3. 데이터 불러오기 및 4. 최종 결과 요약 (제거)
# =============================================================================
# (피팅 및 파라미터 추출, CSV 저장 로직 모두 제거)

# =============================================================================
# 5. 최종 결과 시각화 (두 파일을 순차적으로 로드하여 겹쳐 그리기)
# =============================================================================
try:
    plt.figure(figsize=(12, 8))
    # [수정] ax -> ax1 (왼쪽 Y축)
    ax1 = plt.gca()
    # [수정] ax2 (오른쪽 Y축) 생성
    ax2 = ax1.twinx()
    
    # [수정] 축 리스트를 만들어 파일 정보와 매핑
    axes_list = [ax1, ax2]

    # [수정] 위에서 정의한 파일 리스트를 순회
    for i, config in enumerate(filenames_to_plot):
        
        filename = config["filename"]
        base_color = config["color"]
        current_ax = axes_list[i] # ax1 또는 ax2 할당
        
        print(f"\n--- Loading and Plotting: {filename} on {'Left' if i==0 else 'Right'} Axis ---")
        
        # --- 데이터 불러오기 ---
        try:
            data = np.loadtxt(filename, delimiter=',', skiprows=1)
            v_gs_data, v_ds_data, id_mean_data = data[:, 0], data[:, 1], data[:, 2]

            try:
                id_std_data = data[:, 3]
                print(f" -> Info: Loaded 4th column as error data (id_std_data) for {filename}.")
            except IndexError:
                print(f"!!! Warning: Error data (4th column) not found for {filename}. Plotting without error bars (std=0).")
                id_std_data = np.zeros_like(id_mean_data) # 오차막대가 0으로 표시됨

            v_gs_unique = np.unique(v_gs_data)

        except FileNotFoundError:
            print(f"!!! ERROR: File '{filename}' not found. Skipping this file.")
            continue # 다음 파일로 넘어감
        except Exception as e:
            print(f"!!! ERROR loading {filename}: {e}. Skipping this file.")
            continue

        # [수정] 컬러맵 로직(strong_vgs_values, norm)은 단일 색상을 사용하므로 제거됨
        
        # --- 그래프 그리기 (원본 로직 유지) ---
        for v_gs_val in v_gs_unique:
            mask = np.isclose(v_gs_data, v_gs_val)
            
            vds_plot_subset = v_ds_data[mask]
            ids_mean_plot_subset = id_mean_data[mask]
            ids_std_plot_subset = id_std_data[mask]

            if v_gs_val < V_TH_GLOBAL + V_TH_MARGIN:
                # [수정] lightgray 데이터를 올바른 축(ax1 또는 ax2)에 그림
                current_ax.errorbar(vds_plot_subset, ids_mean_plot_subset * 1000, 
                            yerr=ids_std_plot_subset * 1000,
                            fmt='-o', markersize=3, color='lightgray', 
                            ecolor='lightgray', capsize=3, elinewidth=1,
                            label=f'V_GS={v_gs_val:.2f}V (Skipped)') # 이 라벨은 어차피 표시 안됨
            else:
                # [수정] current_color를 cmap(norm(...)) 대신 지정된 base_color ('red' 또는 'blue')로 설정
                current_color = base_color
                
                # [수정] 올바른 축(ax1 또는 ax2)에 그림
                line, caps, bars = current_ax.errorbar(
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
                
                # [수정] 피팅 결과(plotting_results) 플롯 로직 제거
                
                # [수정] 텍스트 라벨을 올바른 축(ax1 또는 ax2)에 그림
                x_last = vds_plot_subset[-1]
                y_last = ids_mean_plot_subset[-1] * 1000
                current_ax.text(x_last+0.03, y_last, f'  {v_gs_val:.2f} V', 
                        color=current_color, 
                        va='center', # 수직 정렬: 중앙
                        ha='left', # 수평 정렬: 왼쪽 (텍스트가 점 오른쪽으로 그려짐)
                        fontsize=10,
                        fontweight='bold')

    # --- 최종 플롯 설정 (수정) ---
    ax1.set_xlabel('Drain-Source Voltage ($V_{DS}$) [V]', fontsize=30)
    
    # [수정] 왼쪽 Y축 (ax1, Drain) 설정
    ax1.set_ylabel('Drain Current ($I_D$) [mA]', fontsize=30, color='red')
    
    # [수정] 오른쪽 Y축 (ax2, Source) 설정
    ax2.set_ylabel('Source Current ($I_D$) [mA]', fontsize=30, color='blue')
    
    ax1.grid(True, which='both', linestyle='--', linewidth=1.2)

    # [수정] 양쪽 축의 Ylim을 0부터 시작하도록 설정
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    
    # [수정] ax1 틱 설정
    ax1.tick_params(axis='x', which='major', labelsize=24) # X축 틱
    ax1.tick_params(axis='y', which='major', labelsize=24, labelcolor='red') # 왼쪽 Y축 틱
    
    # [수정] ax2 틱 설정
    ax2.tick_params(axis='y', which='major', labelsize=24, labelcolor='blue') # 오른쪽 Y축 틱
    
    current_xlim = ax1.get_xlim()
    ax1.set_xlim(right=current_xlim[1] * 1.05) # 오른쪽으로 10% 여유 공간 추가

    # [수정] 범례 핸들 색상 변경
    drain_handle = mlines.Line2D([], [], color='red', linestyle='-', 
                                 label=filenames_to_plot[0]["label"])
    source_handle = mlines.Line2D([], [], color='blue', linestyle='-', 
                                  label=filenames_to_plot[1]["label"])

    # [수정] ax1을 기준으로 범례 생성
    ax1.legend(handles=[drain_handle, source_handle], 
               loc='upper left', # 위치: 좌측 상단
               frameon=False, # [요청] 사각형 테두리(frame) 제거
               fontsize=30) # 폰트 크기
    
    plt.tight_layout() # 레이아웃 최적화
    plt.show()


except Exception as e:
    # [수정] 파일 개별 오류는 위에서 처리하므로, 여기는 플롯 설정 등 전역 오류 처리
    print(f"An unexpected error occurred during plotting setup: {e}")