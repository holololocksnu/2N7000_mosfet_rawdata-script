import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pydwf import DwfLibrary, DwfAnalogOutNode, DwfAnalogOutFunction, DwfAcquisitionMode, DwfState, DwfAnalogCoupling
import time
import datetime

# =============================================================================
# 1. 사용자 설정
# =============================================================================
MOSFET_MODEL_NAME = "2N7000_Ciss_Phase_Robust_v2"
R_KNOWN = 1e5
AC_FREQUENCY = 5e3
OMEGA = 2 * np.pi * AC_FREQUENCY

V_IN_SWEEP_START = 0.2
V_IN_SWEEP_END = 5.0
V_IN_SWEEP_STEP = 0.1

# [수정] 변수명 변경 및 스윕 횟수 정의
TOTAL_SWEEPS = 10
SAMPLES_PER_POINT = 1  # (기존 SAMPLES_PER_AMPLITUDE)

SAMPLE_RATE = 1e8
RECORD_CYCLES = 10

try:
    plt.rc('font', family='Malgun Gothic')
    plt.rc('axes', unicode_minus=False)
except Exception:
    print("한글 폰트를 찾을 수 없습니다.")
    pass
    
def sine_func(t, amplitude, phase, offset):
    return amplitude * np.sin(OMEGA * t + phase) + offset

# =============================================================================
# 2. 실험 준비 및 실행
# =============================================================================
dwf = DwfLibrary()
v_in_amplitudes = np.arange(V_IN_SWEEP_START, V_IN_SWEEP_END + V_IN_SWEEP_STEP, V_IN_SWEEP_STEP)
summary_results = []

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
samples_filename = f"SAMPLES_DATA_{MOSFET_MODEL_NAME}_{timestamp}.txt"
summary_filename = f"SUMMARY_{MOSFET_MODEL_NAME}_{timestamp}.txt"

print("="*60)
print("MOSFET Ciss & Phase 측정 시스템 (위상 랩핑 해결)")
print(f"   - 모델: {MOSFET_MODEL_NAME}")
# [수정] 변경된 루프 구조 안내
print(f"   - 설정: {TOTAL_SWEEPS}회 스윕, 포인트당 {SAMPLES_PER_POINT}회 측정")
print("="*60)
debug_plot_done = False

# [수정] 모든 스윕의 데이터를 집계하기 위한 딕셔너리 초기화
all_ciss_samples = {amp: [] for amp in v_in_amplitudes}
all_phase_samples = {amp: [] for amp in v_in_amplitudes}
all_fit_errors = {amp: [] for amp in v_in_amplitudes}

try:
    with dwf.deviceControl.open(-1) as device, \
         open(samples_filename, 'w') as f_samples, \
         open(summary_filename, 'w') as f_summary:
        
        f_samples.write("# Input_Amplitude_V\tResistor_V_amp\tGate_V_amp\tAbs_Phase_Diff_deg\n")
        f_summary.write("# Input_Amplitude_V\tMean_Ciss_F\tSEM_Ciss_F\tMean_Abs_Phase_Diff_deg\tSEM_Abs_Phase_Diff_deg\tMean_Fit_Error_V\n")

        wavegen = device.analogOut
        scope = device.analogIn

        # ... (장비 설정 이전과 동일)
        wavegen.nodeEnableSet(0, DwfAnalogOutNode.Carrier, True)
        wavegen.nodeFunctionSet(0, DwfAnalogOutNode.Carrier, DwfAnalogOutFunction.Sine)
        wavegen.nodeFrequencySet(0, DwfAnalogOutNode.Carrier, AC_FREQUENCY)
        wavegen.nodeOffsetSet(0, DwfAnalogOutNode.Carrier, 0.0)
        max_buffer_size = device.analogIn.bufferSizeGet()
        samples_needed_for_cycles = int(SAMPLE_RATE * RECORD_CYCLES / AC_FREQUENCY)
        if samples_needed_for_cycles <= max_buffer_size:
            total_samples = samples_needed_for_cycles
            print(f">> 설정된 {RECORD_CYCLES}주기({total_samples} 샘플)가 버퍼({max_buffer_size} 샘플) 내에 있으므로 그대로 진행합니다.")
        else:
            total_samples = max_buffer_size
            print(f">> 경고: {RECORD_CYCLES}주기({samples_needed_for_cycles} 샘플)는 버퍼({max_buffer_size} 샘플)를 초과합니다.")
            print(f">> 최대 버퍼 크기를 측정 단위로 자동 설정합니다.")
        record_time = total_samples / SAMPLE_RATE
        time_vector = np.arange(total_samples) / SAMPLE_RATE
        scope.channelEnableSet(0, True)
        scope.channelEnableSet(1, True)
        scope.channelCouplingSet(0, DwfAnalogCoupling.DC)
        scope.channelCouplingSet(1, DwfAnalogCoupling.DC)
        scope.channelRangeSet(0, 20.0)
        scope.channelRangeSet(1, 20.0)
        scope.acquisitionModeSet(DwfAcquisitionMode.Record)
        scope.frequencySet(SAMPLE_RATE)
        scope.recordLengthSet(record_time)

        # [수정] TOTAL_SWEEPS (100회)를 위한 새로운 외부 루프
        for sweep_num in range(TOTAL_SWEEPS):
            print(f"\n--- 스윕 {sweep_num + 1}/{TOTAL_SWEEPS} 시작 ---")
            
            # (기존 외부 루프가 내부 루프로 변경됨)
            for i, v_in_amp in enumerate(v_in_amplitudes):
                
                # [수정] current_amp_*_samples 리스트 초기화는 제거됨 -> 전역 딕셔너리 사용
                
                wavegen.nodeAmplitudeSet(0, DwfAnalogOutNode.Carrier, v_in_amp)
                wavegen.configure(0, True)
                
                stabilization_time = 5 / AC_FREQUENCY
                time.sleep(stabilization_time)

                # [수정] SAMPLES_PER_AMPLITUDE -> SAMPLES_PER_POINT (10)
                for j in range(SAMPLES_PER_POINT):
                    # [수정] print 문구 변경
                    print(f"스윕 {sweep_num+1}/{TOTAL_SWEEPS} | V_in = {v_in_amp:.2f} V ({i+1}/{len(v_in_amplitudes)}) - 샘플 {j+1}/{SAMPLES_PER_POINT}", end='\r')
                    
                    scope.configure(False, True)
                    while True:
                        if scope.status(True) == DwfState.Done: break
                        time.sleep(0.005)

                    v_resistor = np.array(scope.statusData(0, total_samples))
                    v_gate = np.array(scope.statusData(1, total_samples))
                    
                    try:
                        amp_guess_res = (np.max(v_resistor) - np.min(v_resistor)) / 2.0
                        p0_res = [amp_guess_res, 0, np.mean(v_resistor)]
                        amp_guess_gate = (np.max(v_gate) - np.min(v_gate)) / 2.0
                        p0_gate = [amp_guess_gate, 0, np.mean(v_gate)]
                        bounds = ([0, -np.inf, -5], [5, np.inf, 5]) 
                        
                        params_res, pcov_res = curve_fit(sine_func, time_vector, v_resistor, p0=p0_res, bounds=bounds)
                        params_gate, pcov_gate = curve_fit(sine_func, time_vector, v_gate, p0=p0_gate, bounds=bounds)
                        
                        perr_res = np.sqrt(np.diag(pcov_res))
                        perr_gate = np.sqrt(np.diag(pcov_gate))
                        fit_error = (perr_res[0] + perr_gate[0]) / 2.0
                        
                        # [수정] 개별 앰프 리스트 -> 전역 딕셔너리에 추가
                        all_fit_errors[v_in_amp].append(fit_error)

                        if np.isclose(v_in_amp, 1.0) and not debug_plot_done:
                            # 디버그 플롯 로직 (변경 없음)
                            print("\n\n>> 디버그 플롯 생성 중 (V_in = 1.0V)... 창을 닫으면 계속 진행됩니다.")
                            fit_resistor = sine_func(time_vector, *params_res)
                            fit_gate = sine_func(time_vector, *params_gate)
                            plt.figure(figsize=(12, 7))
                            plt.plot(time_vector * 1e6, v_resistor, label='CH1 (저항) - 원본 데이터', color='royalblue', alpha=0.7)
                            plt.plot(time_vector * 1e6, v_gate, label='CH2 (게이트) - 원본 데이터', color='coral', alpha=0.7)
                            plt.plot(time_vector * 1e6, fit_resistor, 'b--', label='CH1 - 피팅 결과', linewidth=2)
                            plt.plot(time_vector * 1e6, fit_gate, 'r--', label='CH2 - 피팅 결과', linewidth=2)
                            plt.title(f'디버그: V_in = {v_in_amp:.1f}V 일 때 파형과 피팅 결과', fontsize=16)
                            plt.xlabel('시간 (µs)', fontsize=12)
                            plt.ylabel('전압 (V)', fontsize=12)
                            plt.legend()
                            plt.grid(True)
                            plt.xlim(0, 5 / AC_FREQUENCY * 1e6)
                            plt.show()
                            debug_plot_done = True
                        
                        amp_vres, phase_vres = np.abs(params_res[0]), params_res[1]
                        amp_vgate, phase_vgate = np.abs(params_gate[0]), params_gate[1]

                        # =============================================================
                        # [위상 랩핑 해결] (변경 없음)
                        # =============================================================
                        phase_diff_rad = phase_vgate - phase_vres
                        phase_diff_rad_normalized = np.arctan2(np.sin(phase_diff_rad), np.cos(phase_diff_rad))
                        phase_diff = np.abs(np.degrees(phase_diff_rad_normalized))
                        # =============================================================

                    except (RuntimeError, ValueError):
                        amp_vres, amp_vgate, phase_diff, fit_error = np.nan, np.nan, np.nan, np.nan
                    
                    if not (np.isnan(amp_vres) or np.isnan(amp_vgate)) and amp_vres > 1e-4 and amp_vgate > 1e-4:
                        impedance = amp_vgate / (amp_vres / R_KNOWN)
                        c_val = 1 / (OMEGA * impedance)
                    else:
                        c_val = np.nan
                    
                    # [수정] 개별 앰프 리스트 -> 전역 딕셔너리에 추가
                    all_ciss_samples[v_in_amp].append(c_val)
                    all_phase_samples[v_in_amp].append(phase_diff)
                    
                    # (샘플 파일 쓰기는 그대로 유지)
                    f_samples.write(f"{v_in_amp:.4f}\t{amp_vres:.6f}\t{amp_vgate:.6f}\t{phase_diff:.4f}\n")
                
                # [수정] 통계 및 요약 파일 작성 로직을 모든 스윕이 끝난 후로 이동
                # (이곳에 있던 통계 계산 블록이 제거됨)

        # [수정] 모든 스윕이 완료된 후, 요약(summary) 파일 작성 및 플로팅 데이터 생성
        print("\n\n" + "="*60)
        print("모든 스윕 완료. 통계 계산 및 요약 파일 작성 중...")
        
        for v_in_amp in v_in_amplitudes:
            # 전역 딕셔너리에서 해당 V_in에 대한 모든 샘플(100*10=1000개)을 가져옴
            ciss_samples_for_stat = all_ciss_samples[v_in_amp]
            phase_samples_for_stat = all_phase_samples[v_in_amp]
            fit_errors_for_stat = all_fit_errors[v_in_amp]

            # (기존 통계 계산 로직을 여기에 적용)
            n_samples = len(ciss_samples_for_stat)
            # [수정] n_samples가 0이거나 1일 경우 SEM 계산이 불가능하므로 nan 처리
            sem_ciss = np.nanstd(ciss_samples_for_stat) / np.sqrt(n_samples) if n_samples > 1 else np.nan
            sem_phase = np.nanstd(phase_samples_for_stat) / np.sqrt(n_samples) if n_samples > 1 else np.nan
            mean_fit_error = np.nanmean(fit_errors_for_stat)
            mean_ciss = np.nanmean(ciss_samples_for_stat)
            mean_phase = np.nanmean(phase_samples_for_stat)
            
            # 요약 파일 쓰기
            f_summary.write(f"{v_in_amp:.4f}\t{mean_ciss:.6e}\t{sem_ciss:.6e}\t{mean_phase:.4f}\t{sem_phase:.4f}\t{mean_fit_error:.6e}\n")
            
            # 플로팅을 위한 데이터 추가
            summary_results.append({
                'v_in_amp': v_in_amp, 'mean_ciss': mean_ciss, 'sem_ciss': sem_ciss,
                'mean_phase': mean_phase, 'sem_phase': sem_phase, 'mean_fit_error': mean_fit_error
            })
        
        print("요약 파일 작성이 완료되었습니다.")
        print("="*60)

finally:
    # (이하 장비 리셋 로직은 이전과 동일)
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
# 3. 결과 시각화 (이전과 동일)
# =============================================================================
if summary_results:
    # (이하 그래프 그리는 코드는 이전과 동일)
    v_in_amps = [r['v_in_amp'] for r in summary_results]
    mean_ciss_pF = np.array([r['mean_ciss'] for r in summary_results]) * 1e12
    sem_ciss_pF = np.array([r['sem_ciss'] for r in summary_results]) * 1e12
    mean_phases = [r['mean_phase'] for r in summary_results]
    sem_phases = [r['sem_phase'] for r in summary_results]
    
    fig1, ax1 = plt.subplots(figsize=(12, 7))
    ax1.errorbar(v_in_amps, mean_ciss_pF, yerr=sem_ciss_pF, fmt='o-', capsize=5, label='Ciss 평균 (오차: 표준오차)')
    ax1.set_title(f'MOSFET Ciss vs. 입력 전압 진폭 (위상 문제 해결)\n({MOSFET_MODEL_NAME})', fontsize=16)
    ax1.set_xlabel('입력 전압 진폭 (V_in) [V]', fontsize=12)
    ax1.set_ylabel('입력 커패시턴스 (Ciss) [pF]', fontsize=12)
    ax1.grid(True, which='both', linestyle='--')
    ax1.legend()
    fig1.tight_layout()
    img1_filename = f"PLOT_Ciss_{MOSFET_MODEL_NAME}_{timestamp}.png"
    plt.savefig(img1_filename)
    print(f"\nCiss 그래프가 '{img1_filename}' 파일로 저장되었습니다.")
    
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    ax2.errorbar(v_in_amps, mean_phases, yerr=sem_phases, fmt='o-', capsize=5, color='green', label='절대 위상차 평균 (오차: 표준오차)')
    ax2.set_title(f'게이트-저항 전압 절대 위상차 vs. 입력 전압 진폭 (위상 문제 해결)\n({MOSFET_MODEL_NAME})', fontsize=16)
    ax2.set_xlabel('입력 전압 진폭 (V_in) [V]', fontsize=12)
    ax2.set_ylabel('절대 위상차 |V_gate - V_resistor| [°]', fontsize=12)
    ax2.grid(True, which='both', linestyle='--')
    ax2.legend()
    fig2.tight_layout()
    img2_filename = f"PLOT_AbsPhase_{MOSFET_MODEL_NAME}_{timestamp}.png"
    plt.savefig(img2_filename)
    print(f"Phase 그래프가 '{img2_filename}' 파일로 저장되었습니다.")
    
    plt.show()