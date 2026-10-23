import os
import pandas as pd
import matplotlib.pyplot as plt
import random

# Ścieżka do folderu z wynikami monitorowania GPU
gpu_monitor_dir = './gpumonitor_data'
output_dir = './results/gpumonitor'
os.makedirs(output_dir, exist_ok=True)

# Wczytywanie danych GPU
def load_gpu_data(gpu_monitor_dir):
    gpu_data = {}
    for file in os.listdir(gpu_monitor_dir):
        if file.endswith('.csv'):
            gpu_index = file.split('_')[0].replace('gpu', '')
            file_path = os.path.join(gpu_monitor_dir, file)
            gpu_data[gpu_index] = pd.read_csv(file_path)
    return gpu_data

gpu_data = load_gpu_data(gpu_monitor_dir)

# Analiza statystyk
def analyze_statistics(gpu_data, output_dir):
    stats = {}
    for gpu_index, data in gpu_data.items():
        stats[gpu_index] = {
            'memory_used_max': data['memory_used'].max(),
            'memory_used_mean': data['memory_used'].mean(),
            'memory_used_min': data['memory_used'].min(),
            'gpu_utilization_max': data['gpu_utilization'].max(),
            'gpu_utilization_mean': data['gpu_utilization'].mean(),
            'gpu_utilization_min': data['gpu_utilization'].min(),
            'temperature_max': data['temperature'].max(),
            'temperature_mean': data['temperature'].mean(),
            'temperature_min': data['temperature'].min(),
            'power_usage_max': data['power_usage'].max(),
            'power_usage_mean': data['power_usage'].mean(),
            'power_usage_min': data['power_usage'].min(),
        }

    stats_df = pd.DataFrame(stats).T
    stats_df.to_csv(os.path.join(output_dir, 'gpu_statistics.csv'))

analyze_statistics(gpu_data, output_dir)

# Wizualizacje dla pełnego zakresu i reprezentatywnej grupy
def plot_gpu_metrics(gpu_data, output_dir):
    for gpu_index, data in gpu_data.items():
        plt.figure(figsize=(12, 8))
        plt.suptitle(f'GPU {gpu_index} Metrics')

        plt.subplot(2, 2, 1)
        plt.plot(data['second'], data['memory_used'], label='Memory Used (MB)', color='blue')
        plt.xlabel('Time (s)')
        plt.ylabel('Memory Used (MB)')
        plt.grid(alpha=0.3)

        plt.subplot(2, 2, 2)
        plt.plot(data['second'], data['gpu_utilization'], label='GPU Utilization (%)', color='green')
        plt.xlabel('Time (s)')
        plt.ylabel('Utilization (%)')
        plt.grid(alpha=0.3)

        plt.subplot(2, 2, 3)
        plt.plot(data['second'], data['temperature'], label='Temperature (°C)', color='red')
        plt.xlabel('Time (s)')
        plt.ylabel('Temperature (°C)')
        plt.grid(alpha=0.3)

        plt.subplot(2, 2, 4)
        plt.plot(data['second'], data['power_usage'], label='Power Usage (W)', color='orange')
        plt.xlabel('Time (s)')
        plt.ylabel('Power Usage (W)')
        plt.grid(alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(os.path.join(output_dir, f'gpu_{gpu_index}_metrics.png'))
        plt.close()

        # Generowanie wykresów dla grupy reprezentatywnej
        start_index = random.randint(0, len(data) - 1000)
        representative_group = data.iloc[start_index:start_index + 1000]

        plt.figure(figsize=(12, 8))
        plt.suptitle(f'GPU {gpu_index} Metrics (Representative Group)')

        plt.subplot(2, 2, 1)
        plt.plot(representative_group['second'], representative_group['memory_used'], label='Memory Used (MB)', color='blue')
        plt.xlabel('Time (s)')
        plt.ylabel('Memory Used (MB)')
        plt.grid(alpha=0.3)

        plt.subplot(2, 2, 2)
        plt.plot(representative_group['second'], representative_group['gpu_utilization'], label='GPU Utilization (%)', color='green')
        plt.xlabel('Time (s)')
        plt.ylabel('Utilization (%)')
        plt.grid(alpha=0.3)

        plt.subplot(2, 2, 3)
        plt.plot(representative_group['second'], representative_group['temperature'], label='Temperature (°C)', color='red')
        plt.xlabel('Time (s)')
        plt.ylabel('Temperature (°C)')
        plt.grid(alpha=0.3)

        plt.subplot(2, 2, 4)
        plt.plot(representative_group['second'], representative_group['power_usage'], label='Power Usage (W)', color='orange')
        plt.xlabel('Time (s)')
        plt.ylabel('Power Usage (W)')
        plt.grid(alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(os.path.join(output_dir, f'gpu_{gpu_index}_representative_metrics.png'))
        plt.close()

plot_gpu_metrics(gpu_data, output_dir)

# Propozycja dodatkowej analizy: Analiza współzależności parametrów
def analyze_correlations(gpu_data, output_dir):
    for gpu_index, data in gpu_data.items():
        correlation_matrix = data[['memory_used', 'gpu_utilization', 'temperature', 'power_usage']].corr()
        correlation_matrix.to_csv(os.path.join(output_dir, f'gpu_{gpu_index}_correlations.csv'))

        plt.figure(figsize=(10, 8))
        plt.matshow(correlation_matrix, cmap='coolwarm', fignum=0)
        plt.colorbar()
        plt.title(f'GPU {gpu_index} Parameter Correlations', pad=20, fontsize=14)
        plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45, ha='right', fontsize=7)
        plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45,  fontsize=7)
        plt.subplots_adjust(left=0.2, right=0.8, top=0.85, bottom=0.2)
        plt.savefig(os.path.join(output_dir, f'gpu_{gpu_index}_correlations.png'), dpi=1200)
        plt.close()

analyze_correlations(gpu_data, output_dir)

print(f"Analysis and visualizations saved in {output_dir}")
