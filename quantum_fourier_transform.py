"""Лабораторная работа № 8. Преобразование Фурье, вариант 2."""

from math import pi, sqrt

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_histogram


def make_qft(n):
    circuit = QuantumCircuit(n)
    for q in range(n - 1, -1, -1):
        circuit.h(q)
        for j in range(q - 1, -1, -1):
            circuit.cp(pi / 2**(q - j), j, q)

    for q in range(n // 2):
        circuit.swap(q, n - 1 - q)
    return circuit


def run():
    print("1. Прямое QFT для |17>")
    n = 5
    size = 2**n
    qft = make_qft(n)
    
    # --- СХЕМА 1 (БОЛЬШАЯ) ---
    circuit = QuantumCircuit(n)
    
    # Создаем блок "State Preparation" как на фото
    prep = QuantumCircuit(n, name="State Preparation")
    prep.x(0)
    prep.x(4)
    # Добавляем блок с меткой "17"
    circuit.append(prep.to_gate(label="17"), range(n))
    
    circuit.compose(qft, inplace=True)
    
    # Отрисовка и вывод первой схемы
    fig1 = circuit.draw('mpl', style='default')
    fig1.suptitle('1. Схема прямого QFT для числа 17', fontsize=14)
    fig1.savefig('circuit_large.png', bbox_inches='tight')
    
    # Проверка амплитуд
    actual = Statevector.from_instruction(circuit).data
    expected = []
    for k in range(size):
        expected.append(np.exp(2j * pi * 17 * k / size) / sqrt(size))
    assert np.allclose(actual, expected)
    print(f"Совпадает с теорией: True")
    print(f"Максимальная ошибка: {np.max(np.abs(actual - expected)):.2e}")


    print("\n2. Измерения после QFT")
    # --- СХЕМА 2 (МАЛЕНЬКАЯ) ---
    circuit2 = QuantumCircuit(2)
    
    # Создаем блок U для подготовки состояния |11>
    prep2 = QuantumCircuit(2, name="U")
    prep2.x(0)
    prep2.x(1)
    circuit2.append(prep2.to_gate(label="П 0, п"), range(2))
    
    qft2 = make_qft(2)
    circuit2.compose(qft2, inplace=True)
    circuit2.barrier() # Пунктирная линия
    circuit2.measure_all()
    
    # Отрисовка и вывод второй схемы
    fig2 = circuit2.draw('mpl', style='default')
    fig2.suptitle('2. Схема с измерениями (2 кубита)', fontsize=14)
    fig2.savefig('circuit_small.png', bbox_inches='tight')

    # Моделирование
    state = Statevector.from_instruction(circuit2.remove_final_measurements(inplace=False))
    probabilities = state.probabilities()
    assert np.allclose(probabilities, [0.25, 0.25, 0.25, 0.25])
    state.seed(8)
    shots = 4096
    counts = state.sample_counts(shots)
    
    print("Исход | Вероятность | Частота")
    for outcome in ["00", "01", "10", "11"]:
        count = counts.get(outcome, 0)
        print(f"{outcome:>5} | {probabilities[int(outcome, 2)]:>11.3f} | {count / shots:>7.3f}")

    # --- ГИСТОГРАММА ---
    fig3 = plot_histogram(counts, title="3. Гистограмма результатов измерений", color='tab:blue')
    fig3.savefig('histogram.png', bbox_inches='tight')

    # Показываем все 3 картинки на экране
    plt.show()

    # Остальные проверки
    restored = state.evolve(qft2.inverse())
    assert np.isclose(restored.probabilities()[3], 1)
    print("Проверка обратным QFT: исход |11> восстановлен.")

    print("\n3. Число вентилей и глубина")
    print(f"{'n':>3} {'H':>4} {'CP':>4} {'SWAP':>4} {'Всего':>6} {'Глубина':>8}")
    for n_val in [2, 3, 4, 5, 6, 7, 8, 9, 10, 20]:
        qft_val = make_qft(n_val)
        ops = qft_val.count_ops()
        h = ops.get("h", 0)
        cp = ops.get("cp", 0)
        swap = ops.get("swap", 0)
        assert (h, cp, swap) == (n_val, n_val * (n_val - 1) // 2, n_val // 2)
        print(f"{n_val:3} {h:4} {cp:4} {swap:4} {qft_val.size():6} {qft_val.depth():8}")

    n = 20
    size = 2**n
    print("Для n=20: масштаб прямого DFT =", size**2, "; FFT =", size * n)

    print("\n4. Сложение через фазы")
    n = 3
    size = 2**n
    qft = make_qft(n)
    inverse_qft = qft.inverse()
    for a, b in [(0, 5), (2, 3), (6, 1), (2, 6), (6, 5), (7, 6)]:
        circuit_add = QuantumCircuit(n)
        for q in range(n):
            if (a // 2**q) % 2 == 1:
                circuit_add.x(q)
        circuit_add.compose(qft, inplace=True)
        for q in range(n):
            circuit_add.p(2 * pi * b * 2**q / size, q)
        circuit_add.compose(inverse_qft, inplace=True)
        probabilities = Statevector.from_instruction(circuit_add).probabilities()
        result = int(np.argmax(probabilities))
        assert result == (a + b) % size and np.isclose(probabilities[result], 1)
        print(f"({a} + {b}) mod {size} = {result}; P = {probabilities[result]:.3f}")


if __name__ == "__main__":
    run()
