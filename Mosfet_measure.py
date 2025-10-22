import numpy as np
import matplotlib.pyplot as plt
from pydwf import DwfLibrary, DwfAnalogOutNode, DwfAnalogOutFunction, DwfAcquisitionMode, DwfState, DwfAnalogCoupling
import time

# =============================================================================
# 1. 사용자 설정
# =============================================================================
MOSFET_MODEL_NAME = "2N7000_Full_IV_Characteristics_SEM"
R_SENSE = 100

gs = 0.1
V_GS_VALUES = np.arange(0, 2.2 + gs, gs)

V_DS_SWEEP_START = 0.0
V_DS_SWEEP_END = 5.0
V_DS_SWEEP_STEP = 0.1

NUM_REPETITIONS = 50
STABILIZATION_TIME = 0.001
SAMPLES_TO_AVERAGE = 1

# [샘플링 속도 변경] 스코프의 샘플링 속도 설정 (100 MS/s)
SAMPLE_RATE = 1e8

try:
    plt.rc('font', family='Malgun Gothic')
    plt.rc('axes', unicode_minus=False)
except Exception:
    pass

# =============================================================================
# 2. 실험 준비 및 실행
# =============================================================================
dwf = DwfLibrary()
v_ds_sweep_values = np.arange(V_DS_SWEEP_START, V_DS_SWEEP_END + V_DS_SWEEP_STEP, V_DS_SWEEP_STEP)
all_results = []

print("="*50)
print("MOSFET 전체 특성 곡선 (평균/표준오차) 측정을 시작합니다.")
# ... (이하 출력 메시지는 이전과 동일)
print(f"  - 모델: {MOSFET_MODEL_NAME}")
print(f"  - R_sense: {R_SENSE} Ohm")
print(f"  - V_GS 고정값: {V_GS_VALUES} V")
print(f"  - V_DS 스윕: {V_DS_SWEEP_START}V ~ {V_DS_SWEEP_END}V ({V_DS_SWEEP_STEP}V 간격)")
print(f"  - 반복 측정 횟수: {NUM_REPETITIONS} 회/포인트")
print("="*50)

try:
    with dwf.deviceControl.open(-1) as device:
        wavegen = device.analogOut
        scope = device.analogIn

        wavegen.nodeEnableSet(0, DwfAnalogOutNode.Carrier, True)
        wavegen.nodeFunctionSet(0, DwfAnalogOutNode.Carrier, DwfAnalogOutFunction.DC)
        wavegen.nodeEnableSet(1, DwfAnalogOutNode.Carrier, True)
        wavegen.nodeFunctionSet(1, DwfAnalogOutNode.Carrier, DwfAnalogOutFunction.DC)
        wavegen.configure(0, True)
        wavegen.configure(1, True)

        scope.channelEnableSet(1, True)
        scope.channelCouplingSet(1, DwfAnalogCoupling.DC)
        scope.channelRangeSet(1, 20.0)
        scope.acquisitionModeSet(DwfAcquisitionMode.Record)

        max_buffer_size = device.analogIn.bufferSizeGet()
        if SAMPLES_TO_AVERAGE <= max_buffer_size:
            actual_samples = SAMPLES_TO_AVERAGE
            print(f">> 설정된 샘플 수({actual_samples})가 버퍼({max_buffer_size}) 내에 있으므로 그대로 진행합니다.")
        else:
            actual_samples = max_buffer_size
            print(f">> 경고: 설정된 샘플 수({SAMPLES_TO_AVERAGE})가 버퍼({max_buffer_size})를 초과합니다.")
            print(f">> 최대 버퍼 크기({actual_samples})로 샘플 수를 자동 조정합니다.")
        
        # [샘플링 속도 변경] 사용자가 설정한 SAMPLE_RATE를 사용
        scope.frequencySet(SAMPLE_RATE)
        scope.recordLengthSet(actual_samples / SAMPLE_RATE)

        total_points = len(V_GS_VALUES) * len(v_ds_sweep_values)
        current_point = 0

        for v_gs_const in V_GS_VALUES:
            wavegen.nodeOffsetSet(1, DwfAnalogOutNode.Carrier, v_gs_const)
            time.sleep(0.001)

            for v_ds in v_ds_sweep_values:
                current_point += 1
                print(f"측정 중... ({current_point}/{total_points}) V_GS={v_gs_const:.2f}V, V_DS={v_ds:.2f}V", end='\r')
                
                wavegen.nodeOffsetSet(0, DwfAnalogOutNode.Carrier, v_ds)
                time.sleep(STABILIZATION_TIME)
                
                id_repetitions = []
                for _ in range(NUM_REPETITIONS):
                    scope.configure(False, True)
                    while True:
                        if scope.status(True) == DwfState.Done: break
                        #time.sleep(0.01)

                    voltage_samples = scope.statusData(1, actual_samples)
                    v_sense_avg = np.mean(voltage_samples) if len(voltage_samples) > 0 else 0.0
                    id_repetitions.append(v_sense_avg / R_SENSE)
                
                id_mean = np.mean(id_repetitions)
                # [오차 계산 변경] 표준편차(std) 대신 표준오차(sem) 계산
                id_std = np.std(id_repetitions)
                id_sem = id_std / np.sqrt(len(id_repetitions))
                
                all_results.append([v_gs_const, v_ds, id_mean, id_sem])

finally:
    try:
        with dwf.deviceControl.open(-1) as device:
            device.analogOut.reset(0)
            device.analogOut.reset(1)
            device.analogIn.reset()
            print("\n" + "="*50)
            print("실험 완료. 장비가 리셋되었습니다.")
            print("="*50)
    except Exception as e:
        print(f"\n장비 리셋 중 오류 발생: {e}")

# =============================================================================
# 3. 결과 저장 및 시각화
# =============================================================================
if all_results:
    output_filename = f"{MOSFET_MODEL_NAME}.csv"
    print(f"\n측정된 데이터를 '{output_filename}' 파일로 저장합니다...")
    try:
        with open(output_filename, 'w') as f:
            # [오차 계산 변경] CSV 헤더 수정
            f.write("V_GS(V),V_DS(V),I_D_Mean(A),I_D_SEM(A)\n")
            for res in all_results:
                f.write(f"{res[0]:.6e},{res[1]:.6e},{res[2]:.6e},{res[3]:.6e}\n")
        print("데이터 저장이 완료되었습니다.")
    except Exception as e:
        print(f"파일 저장 중 오류가 발생했습니다: {e}")

    print("\n측정 결과 그래프를 표시합니다.")
    try:
        plt.figure(figsize=(12, 8))
        
        v_gs_unique_values = np.unique([res[0] for res in all_results])

        for v_gs_val in v_gs_unique_values:
            vds_points = [res[1] for res in all_results if res[0] == v_gs_val]
            id_mean_points = np.array([res[2] for res in all_results if res[0] == v_gs_val]) * 1000
            # [오차 계산 변경] 표준오차 데이터를 yerr로 사용
            id_sem_points = np.array([res[3] for res in all_results if res[0] == v_gs_val]) * 1000

            plt.errorbar(vds_points, id_mean_points, yerr=id_sem_points, fmt='o-', 
                         label=f'V_GS = {v_gs_val:.1f} V', markersize=4, capsize=3, elinewidth=1)

        # [오차 계산 변경] 그래프 제목 수정
        plt.title('MOSFET 출력 특성 곡선 (I_D vs V_DS) - 평균 및 표준오차', fontsize=16)
        plt.xlabel('드레인-소스 전압 (V_DS) [V]', fontsize=12)
        plt.ylabel('드레인 전류 평균 (I_D) [mA]', fontsize=12)
        plt.grid(True, which='both', linestyle='--')
        plt.legend(fontsize=10)
        plt.show()

    except Exception as e:
        print(f"그래프 생성 중 오류가 발생했습니다: {e}")
else:
    print("\n측정된 데이터가 없어 파일 저장 및 그래프 생성을 건너뜁니다.")