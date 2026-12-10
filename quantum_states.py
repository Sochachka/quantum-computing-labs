import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_state_qsphere

# Общие настройки шрифта и стиля
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'

# АРБУЗИК

fig = plt.figure(figsize=(10, 9), facecolor='white')
ax = fig.add_subplot(111, projection='3d', facecolor='white')

# Сфера с вырезанным кусочком
u = np.linspace(0, 2 * np.pi, 100)
v = np.linspace(0, np.pi, 100)
U, V = np.meshgrid(u, v)

# Вырезаем сектор (дырка)
phi_min, phi_max = 0.5, 1.3
mask = (U >= phi_min) & (U <= phi_max)

X = np.cos(U) * np.sin(V)
Y = np.sin(U) * np.sin(V)
Z = np.cos(V)

# Скрываем вырезанный кусок через NaN — получается дырка
X_m = np.where(mask, np.nan, X)
Y_m = np.where(mask, np.nan, Y)
Z_m = np.where(mask, np.nan, Z)

# Рисуем ТОЛЬКО СЕТКУ сферы — так она выглядит полой
ax.plot_wireframe(X_m, Y_m, Z_m, color='#b8b8d0',
                  linewidth=0.5, alpha=0.8)

# Экватор
t = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.cos(t), np.sin(t), 0, color='#8888aa', linewidth=1.0, alpha=0.7)

# Точки по краям выреза (дуга вдоль phi_min и phi_max)
theta_edge = np.linspace(0, np.pi, 700)

# Край 1 (phi = phi_min)
x1 = np.cos(phi_min) * np.sin(theta_edge)
y1 = np.sin(phi_min) * np.sin(theta_edge)
z1 = np.cos(theta_edge)
ax.scatter(x1, y1, z1, color='#333333', s=12, zorder=10)

# Край 2 (phi = phi_max)
x2 = np.cos(phi_max) * np.sin(theta_edge)
y2 = np.sin(phi_max) * np.sin(theta_edge)
z2 = np.cos(theta_edge)
ax.scatter(x2, y2, z2, color='#333333', s=12, zorder=10)

# ОСЬ OZ (вертикальная, через центр)
ax.plot([0, 0], [0, 0], [-1.1, 1.1], color='black', linewidth=1.5, zorder=10)

# Подписи полюсов и оси
ax.text(0, 0, 1.15, '|0>', color='#333333', fontsize=11, ha='center')
ax.text(0, 0, -1.15, '|1>', color='#8B6914', fontsize=11, fontweight='bold', ha='center')
ax.text(0.05, 0, 0.5, 'Z', color='black', fontsize=12, fontweight='bold')

# Оси
ax.set_xlabel('X', fontsize=11)
ax.set_ylabel('Y', fontsize=11)
ax.set_zlabel('Z', fontsize=11)
ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_zlim(-1, 1)
ax.set_box_aspect([1, 1, 1])

plt.tight_layout()
plt.show()

# ТЕОРИЯ ПЕРЕД ЗАДАНИЕМ 1-2: Что такое сфера Блоха?
# Сфера Блоха — это геометрический способ представить состояние одного кубита.
# Любое чистое состояние кубита можно изобразить точкой на поверхности сферы:
#   - Северный полюс (ось Z+) = состояние |0>
#   - Южный полюс (ось Z-) = состояние |1>
#   - Экватор = суперпозиции (например, |+X> или |+Y>)
# Угол theta (широта) задаёт вероятность получить 0 или 1.
# Угол phi (долгота) задаёт фазу между |0> и |1>.
# Вектор, выходящий из центра, показывает текущее состояние кубита.
#
# ТЕОРИЯ: Сферическая интерполяция (slerp)
# Обычная линейная интерполяция не подходит для точек на сфере,
# потому что отрезок между двумя точками на сфере проходит ВНУТРИ сферы.
# Slerp (spherical linear interpolation) ведёт вектор по ДУГЕ большого круга,
# сохраняя его длину равной 1. Это позволяет плавно перемещать вектор
# состояния по поверхности сферы Блоха.

# ЗАДАНИЕ 1-2. Траектория на сфере Блоха
# Изобразить перемещение вектора состояния:
#   |1> -> |+Y> -> |+X> -> |-Y>
# Исходный вектор - жёлтый, конечный - чёрный.
# Цвет точек меняется от жёлтого к чёрному,
# прозрачность от 1.0 до 0.75.
# Шаг по долготе: 15°, по широте: 40°.

def slerp(p1, p2, num):
    # Сферическая интерполяция: плавно ведёт вектор от p1 к p2 по дуге
    p1 = np.array(p1, dtype=float); p1 /= np.linalg.norm(p1)
    p2 = np.array(p2, dtype=float); p2 /= np.linalg.norm(p2)
    # Угол между векторами
    omega = np.arccos(np.clip(np.dot(p1, p2), -1, 1))
    if omega < 1e-9:
        return [p1.copy() for _ in range(num)]
    ts = np.linspace(0, 1, num)
    # Формула slerp
    return [(np.sin((1 - t) * omega) / np.sin(omega)) * p1 +
            (np.sin(t * omega) / np.sin(omega)) * p2 for t in ts]

# Ключевые точки состояний на сфере
v_1, v_pY, v_pX, v_mY = [0,0,-1], [0,1,0], [1,0,0], [0,-1,0]

# Считаем количество шагов под углами 15° и 40°
n1 = int(round((np.pi/2) / np.deg2rad(15))) + 1
n2 = int(round((np.pi/2) / np.deg2rad(40))) + 1

# Собираем все точки траектории
points = []
points += slerp(v_1, v_pY, n1)
points += slerp(v_pY, v_pX, n2)[1:]
points += slerp(v_pX, v_mY, n2)[1:]
points = np.array(points)

# Градиент цвета: жёлтый -> чёрный
cmap = LinearSegmentedColormap.from_list('yb', ['#FFD700', '#000000'])
N = len(points)
colors = [cmap(i / (N - 1)) for i in range(N)]
# Прозрачность плавно меняется от 1.0 до 0.75
alphas = [1.0 - 0.25 * i / (N - 1) for i in range(N)]

# Рисуем сферу Блоха
fig = plt.figure(figsize=(10, 9), facecolor='#f7f7fb')
ax = fig.add_subplot(111, projection='3d', facecolor='#f7f7fb')

# Сетка сферы
u, v = np.mgrid[0:2*np.pi:60j, 0:np.pi:30j]
xs = np.cos(u) * np.sin(v)
ys = np.sin(u) * np.sin(v)
zs = np.cos(v)
ax.plot_wireframe(xs, ys, zs, color='#b8b8d0', linewidth=0.5, alpha=0.8)

# Экватор выделяем отдельно
t = np.linspace(0, 2*np.pi, 200)
ax.plot(np.cos(t), np.sin(t), 0, color='#8888aa', linewidth=1.0, alpha=0.7)

# Наносим точки траектории
for i, p in enumerate(points):
    ax.scatter(p[0], p[1], p[2], color=colors[i], alpha=alphas[i],
               s=55, edgecolors='#333333', linewidths=0.5, zorder=5)

# Стрелки исходного и конечного состояний
ax.quiver(0,0,0, *v_1,  color='#FFD700', arrow_length_ratio=0.13,
          linewidth=3, zorder=6)
ax.quiver(0,0,0, *v_mY, color='#111111', arrow_length_ratio=0.13,
          linewidth=3, zorder=6)

# Подписи осей
ax.set_xlabel('X', fontsize=12, labelpad=8)
ax.set_ylabel('Y', fontsize=12, labelpad=8)
ax.set_zlabel('Z', fontsize=12, labelpad=8)
ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)

# Подписи ключевых состояний на сфере
ax.text(*v_1,  '  |1>',  color='#8B6914', fontsize=12, fontweight='bold')
ax.text(*v_pY, '  |+Y>', color='#333333', fontsize=11)
ax.text(*v_pX, '  |+X>', color='#333333', fontsize=11)
ax.text(*v_mY, '  |-Y>', color='#000000', fontsize=12, fontweight='bold')
ax.text(0,0,1,  '|0>',   color='#333333', fontsize=11, ha='center')

# Заголовок графика
ax.set_title(
    "ЗАДАНИЕ 1-2. Траектория на сфере Блоха\n"
    "|1⟩ → |+Y⟩ → |+X⟩ → |−Y⟩",
    fontsize=14, fontweight='bold', pad=20
)

# Пояснительный текст под графиком
fig.text(0.5, 0.02,
         "Исходный вектор — жёлтый, конечный — чёрный. "
         "Шаг по долготе 15°, по широте 40°.",
         ha='center', fontsize=11, style='italic', color='#444444')

plt.tight_layout()
plt.show()


# ТЕОРИЯ ПЕРЕД ЗАДАНИЕМ 3: Что такое Q-сфера?
# Q-сфера — это обобщение сферы Блоха для МНОГОКУБИТНЫХ систем.
# Для n кубитов используется 2^n базисных состояний.
# Точки на Q-сфере соответствуют базисным состояниям (например, |000>, |111>).
# Размер и цвет точки показывают амплитуду вероятности этого состояния.
# Чем больше точка — тем выше вероятность обнаружить систему в этом состоянии.
# Q-сфера помогает наглядно увидеть, как распределены вероятности
# в многокубитной системе.

# ЗАДАНИЕ 3. Q-сфера для 5-кубитного вектора
# Компоненты: 0, 7, 15, 27, 30
# Амплитуды: 1/(4√2), 1/(2√2), 3/(4√2), √2, 1/4

# ТЕОРИЯ: Для 5 кубитов размерность вектора состояния = 2^5 = 32
# Индекс в массиве — это десятичная запись двоичного состояния.
# Например, state[7] — это состояние |00111>.
state = np.zeros(32, dtype=complex)
state[0]  = 1 / (4 * np.sqrt(2))
state[7]  = 1 / (2 * np.sqrt(2))
state[15] = 3 / (4 * np.sqrt(2))
state[27] = np.sqrt(2)
state[30] = 1 / 4

# Нормируем состояние (иначе Q-сфера не построится)
state_norm = state / np.linalg.norm(state)

fig = plot_state_qsphere(state_norm, figsize=(10, 9))
fig.suptitle(
    "ЗАДАНИЕ 3. Q-сфера (нормированное состояние)\n"
    "Компоненты: 0, 7, 15, 27, 30",
    fontsize=14, fontweight='bold', y=0.98
)
plt.show()


# ТЕОРИЯ ПЕРЕД ЗАДАНИЕМ 4: Правило Борна
# Сумма квадратов модулей всех амплитуд квантового состояния должна быть равна 1:
#   |a0|^2 + |a1|^2 + ... + |aN|^2 = 1
# Это фундаментальное правило квантовой механики.
# Если оно нарушено — состояние не является физически допустимым.
# При нарушении правила Борна Q-сфера может перестать быть симметричной.

# ЗАДАНИЕ 4. Проверка правила Борна

# Считаем сумму квадратов амплитуд до замены
norm = np.sum(np.abs(state) ** 2)
print(f"Сумма |a|^2 = {norm}")

# Меняем амплитуду 27-й компоненты
state_fixed = state.copy()
state_fixed[27] = 1 / np.sqrt(2)
norm_fixed = np.sum(np.abs(state_fixed) ** 2)
print(f"Сумма |a|^2 после замены = {norm_fixed}")

fig = plot_state_qsphere(state_fixed, figsize=(10, 9))
fig.suptitle(
    "ЗАДАНИЕ 4. Q-сфера после исправления амплитуды\n"
    "Компонента 27: √2 → 1/√2  (сумма |a|² = 1)",
    fontsize=14, fontweight='bold', y=0.98
)
plt.show()
