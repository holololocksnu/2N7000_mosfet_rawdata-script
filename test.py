import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pydwf import DwfLibrary, DwfAnalogOutNode, DwfAnalogOutFunction, DwfAcquisitionMode, DwfState, DwfAnalogCoupling
import time
import datetime
import matplotlib.cm as cm # [추가] 컬러맵 사용을 위해

# =============================================================================
# 1. 사용자 설정 (이중 스윕 + 반복 스윕 설정)
# =============================================================================
MOSFET_MODEL_NAME = "2N7000_Ciss_vs_Freq_and_DC_Offset_MultiSweep_v1" # [수정] 모델명 변경
R_KNOWN = 1e5

# [수정] DC 오프셋 스윕 설정 (외부 루프)
DC_OFFSET_SWEEP_START = 0.4
DC_OFFSET_SWEEP_END = 4.4
DC_OFFSET_SWEEP_STEP = 1 

# [수정] 주파수 스윕 설정 (내부 루프)
FREQ_SWEEP_START = 100.0    # 100 Hz
FREQ_SWEEP_END = 50000.0  # 50 kHz
FREQ_SWEEP_POINTS = 200     # 200 포인트

# [수정] AC 진폭 고정
AC_AMPLITUDE_FIXED = 0.2 

# [수정] 전체 스윕 반복 횟수
TOTAL_SWEEPS = 100
# [수정] 각 (DC, Freq) 포인트당 샘플 수는 1회로 고정 (반복 스윕으로 통계 확보)
SAMPLES_PER_POINT = 1 # (기존 SAMPLES_PER_AMPLITUDE)

# [수정] 동적 샘플링 설정 (이전과 동일)
TARGET_POINTS_PER_CYCLE = 500 
ORIGINAL_TARGET_CYCLES = 20   
MAX_HARDWARE_SAMPLE_RATE = 1e8 

try:
    plt.rc('font', family='Malgun Gothic')
    plt.rc('axes', unicode_minus=False)
except Exception:
    print("한글 폰트를 찾을 수 없습니다.")
    pass
    
# (sine_func는 루프 내 람다 함수로 대체됨)

# =============================================================================
# 2. 실험 준비 및 실행
# =============================================================================
dwf = DwfLibrary()
# [수정] 스윕 리스트 생성
dc_offsets = np.arange(DC_OFFSET_SWEEP_START, DC_OFFSET_SWEEP_END + DC_OFFSET_SWEEP_STEP, DC_OFFSET_SWEEP_STEP)
frequencies = np.logspace(np.log10(FREQ_SWEEP_START), np.log10(FREQ_SWEEP_END), FREQ_SWEEP_POINTS)

# [수정] 모든 스윕 결과를 저장할 딕셔너리 초기화
# 키: (dc_offset, frequency) 튜플
# 값: {'ciss': [c1, c2,...], 'phase': [p1, p2,...], 'fit_error': [e1, e2,...]}
all_results_dict = {} 

summary_results = [] # 최종 플로팅용 요약 결과를 저장할 리스트

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
samples_filename = f"SAMPLES_DATA_{MOSFET_MODEL_NAME}_{timestamp}.txt"
summary_filename = f"SUMMARY_{MOSFET_MODEL_NAME}_{timestamp}.txt"

print("="*60)
print("MOSFET Ciss & Phase vs. 주파수 (DC 오프셋별) - 반복 스윕 측정")
print(f"   - 모델: {MOSFET_MODEL_NAME}")
print(f"   - AC 진폭: {AC_AMPLITUDE_FIXED:.2f} V (고정)")
print(f"   - DC 오프셋: {DC_OFFSET_SWEEP_START}V ~ {DC_OFFSET_SWEEP_END}V 스윕 ({len(dc_offsets)} 포인트)")
print(f"   - 주파수: {FREQ_SWEEP_START}Hz ~ {FREQ_SWEEP_END}Hz (로그 스케일, {FREQ_SWEEP_POINTS} 포인트)")
print(f"   - 반복 스윕: {TOTAL_SWEEPS} 회")
print("="*60)
debug_plot_done = False 

try:
    with dwf.deviceControl.open(-1) as device, \
         open(samples_filename, 'w') as f_samples, \
         open(summary_filename, 'w') as f_summary:
        
        # [수정] 파일 헤더에 DC_Offset_V 추가
        f_samples.write("# Sweep_Num\tDC_Offset_V\tFrequency_Hz\tResistor_V_amp\tGate_V_amp\tImpedance_Phase_deg\tCalc_Ciss_F\n")
        f_summary.write("# DC_Offset_V\tFrequency_Hz\tMean_Ciss_F\tSEM_Ciss_F\tMean_Impedance_Phase_deg\tSEM_Impedance_Phase_deg\tMean_Fit_Error_V\n")

        wavegen = device.analogOut
        scope = device.analogIn

        # ... (장비 설정) ...
        wavegen.nodeEnableSet(0, DwfAnalogOutNode.Carrier, True)
        wavegen.nodeFunctionSet(0, DwfAnalogOutNode.Carrier, DwfAnalogOutFunction.Sine)
        wavegen.nodeAmplitudeSet(0, DwfAnalogOutNode.Carrier, AC_AMPLITUDE_FIXED)
        
        # (스코프 설정)
        max_buffer_size = device.analogIn.bufferSizeGet()
        print(f">> 최대 하드웨어 버퍼 크기: {max_buffer_size} 샘플")
        
        scope.channelEnableSet(0, True)
        scope.channelEnableSet(1, True)
        scope.channelCouplingSet(0, DwfAnalogCoupling.DC)
        scope.channelCouplingSet(1, DwfAnalogCoupling.DC)
        scope.channelRangeSet(0, 20.0)
        scope.channelRangeSet(1, 20.0)
        scope.acquisitionModeSet(DwfAcquisitionMode.Record)
        
        # [수정] 가장 바깥 루프: 전체 스윕 반복
        for sweep_num in range(TOTAL_SWEEPS):
            print(f"\n===== 스윕 {sweep_num + 1}/{TOTAL_SWEEPS} 시작 =====")
            
            # [수정] 외부 루프: DC 오프셋 스윕
            for dc_idx, dc_offset in enumerate(dc_offsets):
                # DC 오프셋 설정
                wavegen.nodeOffsetSet(0, DwfAnalogOutNode.Carrier, dc_offset)
                
                # [수정] 내부 루프: 주파수 스윕
                for freq_idx, freq in enumerate(frequencies):
                    
                    current_omega = 2 * np.pi * freq
                    
                    # [수정] current_point_* 리스트 제거 -> 단일 측정 후 all_results_dict에 추가
                    
                    # 주파수 설정
                    wavegen.nodeFrequencySet(0, DwfAnalogOutNode.Carrier, freq)
                    wavegen.configure(0, True)
                    
                    # --- 동적 샘플링 로직 (변경 없음) ---
                    ideal_sample_rate = freq * TARGET_POINTS_PER_CYCLE
                    final_sample_rate = min(ideal_sample_rate, MAX_HARDWARE_SAMPLE_RATE)
                    points_per_cycle_at_final_rate = final_sample_rate / freq
                    ideal_total_samples = points_per_cycle_at_final_rate * ORIGINAL_TARGET_CYCLES
                    if ideal_total_samples <= max_buffer_size:
                        final_total_samples = int(ideal_total_samples)
                    else:
                        max_cycles_possible = int(max_buffer_size / points_per_cycle_at_final_rate)
                        final_cycles = max(1, max_cycles_possible) 
                        final_total_samples = int(final_cycles * points_per_cycle_at_final_rate)
                    
                    scope.frequencySet(final_sample_rate)
                    record_time = final_total_samples / final_sample_rate
                    scope.recordLengthSet(record_time)
                    time_vector = np.arange(final_total_samples) / final_sample_rate
                    actual_cycles = final_total_samples / points_per_cycle_at_final_rate
                    # --- 동적 샘플링 끝 ---
                    
                    # 안정화 시간
                    stabilization_time = 10 / freq 
                    time.sleep(max(stabilization_time, 0.01)) 

                    # [수정] SAMPLES_PER_POINT (1회) 루프
                    for j in range(SAMPLES_PER_POINT): # 이 루프는 이제 1번만 돕니다.
                        # [수정] print 문구 변경 (Sweep 번호 추가)
                        print(f"Sweep {sweep_num+1}/{TOTAL_SWEEPS} | DC={dc_offset:.2f}V ({dc_idx+1}/{len(dc_offsets)}) | Freq={freq:.1f}Hz ({freq_idx+1}/{len(frequencies)})", end='\r')
                        
                        scope.configure(False, True)
                        while True:
                            if scope.status(True) == DwfState.Done: break
                            time.sleep(0.005)

                        v_resistor_full = np.array(scope.statusData(0, final_total_samples))
                        v_gate_full = np.array(scope.statusData(1, final_total_samples))
                        time_vector_full = time_vector 
                        
                        # --- 양 끝 2주기 제외 로직 (변경 없음) ---
                        start_idx = 0
                        end_idx = final_total_samples 
                        if actual_cycles > 4: 
                            skip_samples = int(points_per_cycle_at_final_rate * 2) 
                            start_idx = skip_samples
                            end_idx = final_total_samples - skip_samples
                            time_vector_fit = time_vector[start_idx:end_idx]
                            v_resistor_fit = v_resistor_full[start_idx:end_idx]
                            v_gate_fit = v_gate_full[start_idx:end_idx]
                        else:
                            time_vector_fit = time_vector_full
                            v_resistor_fit = v_resistor_full
                            v_gate_fit = v_gate_full
                        # --- 주기 제외 끝 ---

                        fit_func = lambda t, amplitude, phase, offset: \
                                        amplitude * np.sin(current_omega * t + phase) + offset

                        # --- 피팅 및 계산 (변경 없음) ---
                        try:
                            amp_guess_res = (np.max(v_resistor_fit) - np.min(v_resistor_fit)) / 2.0
                            p0_res = [amp_guess_res, 0, np.mean(v_resistor_fit)] 
                            amp_guess_gate = (np.max(v_gate_fit) - np.min(v_gate_fit)) / 2.0
                            p0_gate = [amp_guess_gate, 0, np.mean(v_gate_fit)]   
                            bounds = ([0, -np.inf, -10], [5, np.inf, 10]) 
                            
                            params_res, pcov_res = curve_fit(fit_func, time_vector_fit, v_resistor_fit, p0=p0_res, bounds=bounds)
                            params_gate, pcov_gate = curve_fit(fit_func, time_vector_fit, v_gate_fit, p0=p0_gate, bounds=bounds)
                            
                            perr_res = np.sqrt(np.diag(pcov_res))
                            perr_gate = np.sqrt(np.diag(pcov_gate))
                            fit_error = (perr_res[0] + perr_gate[0]) / 2.0
                            # [수정] current_point_fit_errors 리스트 대신 직접 저장할 변수 사용
                            
                            # (디버그 플롯 로직은 첫 스윕, 첫 포인트에서만 동작 - 변경 없음)
                            if sweep_num == 0 and dc_idx == 0 and freq_idx == 0 and not debug_plot_done:
                                # ... (디버그 플롯 코드, 변경 없음) ...
                                debug_plot_done = True
                            
                            amp_vres, phase_vres = np.abs(params_res[0]), params_res[1]
                            amp_vgate, phase_vgate = np.abs(params_gate[0]), params_gate[1]

                            # --- Ciss, Phase 계산 (변경 없음) ---
                            if amp_vres > 1e-6: 
                                impedance_mag = amp_vgate / (amp_vres / R_KNOWN)
                            else:
                                impedance_mag = np.nan
                            phase_z_rad = phase_vgate - phase_vres
                            phase_z_rad_normalized = np.arctan2(np.sin(phase_z_rad), np.cos(phase_z_rad))
                            phase_z_deg = np.degrees(phase_z_rad_normalized)
                            if not np.isnan(impedance_mag) and impedance_mag > 1e-9:
                                c_val = 1 / (current_omega * impedance_mag) 
                            else:
                                c_val = np.nan
                            # --- 계산 끝 ---

                        except (RuntimeError, ValueError) as e:
                            # print(f"!!! 피팅 실패: {e}", end='\r') # 너무 자주 출력될 수 있으므로 주석 처리
                            amp_vres, amp_vgate, fit_error = np.nan, np.nan, np.nan
                            phase_z_deg, c_val = np.nan, np.nan
                        
                        # --- [수정] 결과를 글로벌 딕셔너리에 추가 ---
                        key = (dc_offset, freq)
                        if key not in all_results_dict:
                            all_results_dict[key] = {'ciss': [], 'phase': [], 'fit_error': []}
                        
                        all_results_dict[key]['ciss'].append(c_val)
                        all_results_dict[key]['phase'].append(phase_z_deg)
                        all_results_dict[key]['fit_error'].append(fit_error)
                        
                        # --- 샘플 파일 작성 (Sweep 번호 추가) ---
                        f_samples.write(f"{sweep_num+1}\t{dc_offset:.4f}\t{freq:.4e}\t{amp_vres:.6f}\t{amp_vgate:.6f}\t{phase_z_deg:.4f}\t{c_val:.6e}\n")
                        
                    # [수정] 포인트별 통계 계산 및 summary_results.append 제거

        # =============================================================
        # [수정] 모든 스윕 완료 후 통계 계산 및 요약 파일 작성
        # =============================================================
        print("\n\n" + "="*60)
        print("모든 스윕 완료. 통계 계산 및 요약 파일 작성 중...")

        # 정렬된 키 순서로 처리 (DC 오프셋 -> 주파수 순)
        sorted_keys = sorted(all_results_dict.keys(), key=lambda x: (x[0], x[1]))

        for key in sorted_keys:
            dc_offset, freq = key
            ciss_list = all_results_dict[key]['ciss']
            phase_list = all_results_dict[key]['phase']
            fit_error_list = all_results_dict[key]['fit_error']
            
            n_samples = len(ciss_list)
            sem_ciss = np.nanstd(ciss_list) / np.sqrt(n_samples) if n_samples > 1 else np.nan
            sem_phase = np.nanstd(phase_list) / np.sqrt(n_samples) if n_samples > 1 else np.nan
            mean_fit_error = np.nanmean(fit_error_list)
            mean_ciss = np.nanmean(ciss_list)
            mean_phase = np.nanmean(phase_list)
            
            # 요약 파일 작성
            f_summary.write(f"{dc_offset:.4f}\t{freq:.4e}\t{mean_ciss:.6e}\t{sem_ciss:.6e}\t{mean_phase:.4f}\t{sem_phase:.4f}\t{mean_fit_error:.6e}\n")
            
            # 플로팅용 리스트에 추가
            summary_results.append({
                'dc_offset': dc_offset, 
                'frequency': freq, 
                'mean_ciss': mean_ciss, 'sem_ciss': sem_ciss,
                'mean_phase': mean_phase, 'sem_phase': sem_phase, 
                'mean_fit_error': mean_fit_error
            })
            
        print("요약 파일 작성이 완료되었습니다.")
        print("="*60)

finally:
    # (장비 리셋 로직은 이전과 동일)
    try:
        with dwf.deviceControl.open(-1) as device:
            device.analogOut.reset(0)
            device.analogIn.reset()
            print("\n" + "="*60)
            print("실험 완료. 장비가 초기화되었습니다.")
            print(f"Samples 데이터가 '{samples_filename}'에 저장되었습니다.")
            print(f"Summary 데이터가 '{summary_filename}'에 저장되었습니다.")
            print("="*60)
    except Exception as e:
        print(f"\n장비 초기화 중 오류 발생: {e}")

# =============================================================================
# 3. 결과 시각화 (DC 오프셋별 컬러맵 적용)
# =============================================================================
if summary_results:
    # --- 컬러맵 설정 ---
    cmap = cm.viridis 
    norm = plt.Normalize(vmin=DC_OFFSET_SWEEP_START, vmax=DC_OFFSET_SWEEP_END)
    
    # --- Figure 준비 ---
    fig_ciss, ax_ciss = plt.subplots(figsize=(12, 7))
    fig_phase, ax_phase = plt.subplots(figsize=(12, 7))
    
    # --- DC 오프셋별로 데이터 분리 및 플로팅 ---
    # plotted_offsets = [] # 더 이상 필요 없음
    for dc_offset_val in dc_offsets:
        results_for_this_offset = [r for r in summary_results if np.isclose(r['dc_offset'], dc_offset_val)]
        if not results_for_this_offset: continue 
        
        freqs_plot = [r['frequency'] for r in results_for_this_offset]
        ciss_plot = np.array([r['mean_ciss'] for r in results_for_this_offset]) * 1e12
        ciss_err = np.array([r['sem_ciss'] for r in results_for_this_offset]) * 1e12
        phase_plot = [r['mean_phase'] for r in results_for_this_offset]
        phase_err = [r['sem_phase'] for r in results_for_this_offset]
        
        color = cmap(norm(dc_offset_val))
        
        ax_ciss.errorbar(freqs_plot, ciss_plot, yerr=ciss_err, fmt='o-', capsize=3, color=color, markersize=4, label=f'DC={dc_offset_val:.1f}V')
        ax_phase.errorbar(freqs_plot, phase_plot, yerr=phase_err, fmt='o-', capsize=3, color=color, markersize=4, label=f'DC={dc_offset_val:.1f}V')

    # --- Ciss 그래프 설정 ---
    ax_ciss.set_title(f'MOSFET Ciss vs. 주파수 (DC 오프셋별, {TOTAL_SWEEPS}회 평균)\n({MOSFET_MODEL_NAME})', fontsize=16) # [수정] 제목
    ax_ciss.set_xlabel('주파수 (Hz)', fontsize=12) 
    ax_ciss.set_ylabel('입력 커패시턴스 (Ciss) [pF]', fontsize=12)
    ax_ciss.set_xscale('log') 
    ax_ciss.grid(True, which='both', linestyle='--')
    sm_ciss = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_ciss.set_array([])
    cbar_ciss = fig_ciss.colorbar(sm_ciss, ax=ax_ciss)
    cbar_ciss.set_label('DC 오프셋 (V)', fontsize=12)
    fig_ciss.tight_layout()
    img1_filename = f"PLOT_Ciss_{MOSFET_MODEL_NAME}_{timestamp}.png"
    #plt.savefig(img1_filename)
    print(f"\nCiss 그래프가 '{img1_filename}' 파일로 저장되었습니다.")
    
    # --- 위상 그래프 설정 ---
    ax_phase.set_title(f'게이트 임피던스 위상($\Phi_Z$) vs. 주파수 (DC 오프셋별, {TOTAL_SWEEPS}회 평균)\n({MOSFET_MODEL_NAME})', fontsize=16) # [수정] 제목
    ax_phase.set_xlabel('주파수 (Hz)', fontsize=12) 
    ax_phase.set_ylabel('임피던스 위상 $\Phi_Z$ (V_G - I) [°]', fontsize=12) 
    ax_phase.set_xscale('log') 
    ax_phase.grid(True, which='both', linestyle='--')
    sm_phase = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_phase.set_array([])
    cbar_phase = fig_phase.colorbar(sm_phase, ax=ax_phase)
    cbar_phase.set_label('DC 오프셋 (V)', fontsize=12)
    fig_phase.tight_layout()
    img2_filename = f"PLOT_ImpedancePhase_{MOSFET_MODEL_NAME}_{timestamp}.png" 
    #plt.savefig(img2_filename)
    print(f"임피던스 위상 그래프가 '{img2_filename}' 파일로 저장되었습니다.")
    
    # [수정] Rg 그래프 제거

    plt.show()