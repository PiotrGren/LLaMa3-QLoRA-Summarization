import os
import time
import threading
import pandas as pd
from pynvml import nvmlInit, nvmlShutdown, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo, \
                   nvmlDeviceGetTemperature, nvmlDeviceGetPowerUsage, nvmlDeviceGetUtilizationRates


class GPUMonitor:
    def __init__(self, output_folder="./data"):
        self.output_folder = output_folder
        self.monitoring = False
        self.data = []
        self.threads = []

    def _collect_metrics(self, gpu_index):
        nvmlInit()
        device = nvmlDeviceGetHandleByIndex(gpu_index)
        gpu_data = []
        second_counter = 0

        while self.monitoring:
            # Pobieranie danych GPU
            memory = nvmlDeviceGetMemoryInfo(device)
            utilization = nvmlDeviceGetUtilizationRates(device)
            temperature = nvmlDeviceGetTemperature(device, 0)  # 0 = GPU sensor
            power = nvmlDeviceGetPowerUsage(device) / 1000  # w watach

            # Zapisywanie danych
            gpu_data.append({
                "second": second_counter,
                "timestamp": time.time(),
                "memory_used": memory.used / (1024**2),  # MB
                "memory_free": memory.free / (1024**2),  # MB
                "gpu_utilization": utilization.gpu,  # %
                "temperature": temperature,  # °C
                "power_usage": power  # W
            })

            second_counter += 1
            time.sleep(1)

        # Zapis danych do pliku CSV
        df = pd.DataFrame(gpu_data)
        output_file = os.path.join(self.output_folder, f"gpu{gpu_index + 1}_monitor.csv")
        df.to_csv(output_file, index=False)
        print(f"GPU{gpu_index} data saved in: {output_file}")
        nvmlShutdown()

    def start(self, output_folder, num_gpus):
        """Uruchomienie monitorowania"""
        if output_folder:
            self.output_folder = output_folder
        self.monitoring = True
        self.threads = []
        os.makedirs(self.output_folder, exist_ok=True)

        for gpu_index in range(num_gpus):
            thread = threading.Thread(target=self._collect_metrics, args=(gpu_index,))
            self.threads.append(thread)
            thread.start()

    def stop(self):
        """Zatrzymanie monitorowania i zapisanie zebranych danych"""
        self.monitoring = False
        
        for thread in self.threads:
            thread.join()


def gen(model, prompt, max_length, tokenizer, **kwargs):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    output = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_length,
        **kwargs
    )
    return tokenizer.decode(output[0], skip_special_tokens=True)




def printout(response, real, task):
    dash_line = '-'.join('' for x in range(100))
    line = f'\n{dash_line}\n'
    
    instruct = response.split('Output:\n')[0]
    output = response.split('Output:\n')[1]
    
    print(line)
    print(f'INPUT PROMPT:\n\n{instruct}')
    print(line)
    if task == 'sentiment':
        print(f'HUMAN SENTIMENT FEEDBACK:\n\n{real}')
    elif task == 'highlight':
        print(f'HUMAN ARTICLE SUMMARY:\n\n{real}')
    print(line)
    print(f'MODEL GENERATION - ZERO SHOT:\n\n{output}')
    print(line)



def count_parameters(model):
    """
    Funkcja do obliczania parametrów modelu.
    Zwraca liczbę wszystkich parametrów, trenowalnych parametrów oraz procent trenowalnych.
    """
    total_params = 0
    trainable_params = 0
    
    for param in model.parameters():
        total_params += param.numel()  # Dodaj liczbę elementów (parametrów)
        if param.requires_grad:
            trainable_params += param.numel()
    
    percentage_trainable = (trainable_params / total_params) * 100 if total_params > 0 else 0
    return total_params, trainable_params, percentage_trainable



def print_trainable_parameters(model):
    total, trainable, percentage = count_parameters(model)
    
    print(f"All model parameters: {total:,}")
    print(f"Trainable model parameters: {trainable:,}")
    print(f"Percentage of trainable parameters: {percentage:.2f}%")
