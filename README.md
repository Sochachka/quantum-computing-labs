# Моделирование квантовых вычислений

Две учебные работы на Python с Qiskit, NumPy и Matplotlib. Симуляции выполняются локально.

| Файл | Что показывает |
| --- | --- |
| `quantum_states.py` | Состояния кубита на сфере Блоха, траектория между состояниями и визуализация многокубитного состояния на Q-сфере |
| `quantum_fourier_transform.py` | Квантовое преобразование Фурье, распределение результатов измерений и восстановление состояния обратным преобразованием |

## Запуск

Проверено на Python 3.10. Из папки проекта выполните:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe quantum_states.py
.\.venv\Scripts\python.exe quantum_fourier_transform.py
```

Вторая работа сравнивает вычисленные амплитуды с теоретическими и сохраняет две схемы и гистограмму в PNG.

![Распределение результатов 4096 измерений после QFT](qft-example.png)
