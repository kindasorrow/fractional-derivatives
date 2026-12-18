import csv
import numpy as np
import mpmath as mp
from scipy.optimize import least_squares
from functools import lru_cache
import matplotlib.pyplot as plt

#Размеры полки и геометрия — SI
L = 1.2          #пролёт, м
b = 0.45         #ширина, м
h = 0.04         #толщина, м
I = b * h**3 / 12

#Синтетические "истинные" параметры
E_true = 2.5e9       #Па
C_true = 8.0e9       #Па * с**beta
beta_true = 0.35

@lru_cache(maxsize=None)
def mittag_leffler_E_beta(z_rounded, beta_rounded):
    #Численное E_beta(z) для скалярных аргументов
    z = mp.mpf(z_rounded)
    beta = mp.mpf(beta_rounded)
    return float(mp.nsum(
        lambda k: z**k / mp.gamma(beta * k + 1),
        [0, mp.inf]
    ))

def fractional_kelvin_voigt_deflection(
    x, t, P, E, C, beta, L=L, I=I, modes=401
):
    """
    Просто опёртая балка с центральной ступенчатой нагрузкой.

    Пространственная часть — классическая балка Эйлера—Бернулли.
    Временная податливость — fractional Kelvin–Voigt:
        J(t) = (1/E) * [1 - E_beta(-(E/C) * t**beta)].

    x: координаты, м
    t: время после приложения нагрузки, с
    P: нагрузка, Н
    E: модуль упругости, Па
    C: параметр springpot, Па * с**beta
    beta: порядок дробной производной, 0 < beta < 1
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)

    if np.any(t < 0):
        raise ValueError("Время t должно быть неотрицательным.")
    if E <= 0 or C <= 0:
        raise ValueError("E и C должны быть положительными.")
    if not (0 < beta < 1):
        raise ValueError("Для springpot задайте 0 < beta < 1.")

    n = np.arange(1, modes + 1, dtype=float)
    odd = (n % 2 == 1)
    k = n[odd] * np.pi / L

    #Упругий модальный прогиб при заданном E
    spatial = (
        P / (E * I * L)
        * np.sin(k[:, None] * x[None, :])
        * np.sin(n[odd, None] * np.pi / 2)
        / k[:, None]**4
    ).sum(axis=0)

    #J(t) / (1/E): от нуля при t=0 до единицы при t -> бесконечности
    creep_factor = []
    for ti in t:
        if ti == 0:
            creep_factor.append(0.0)
        else:
            z = -(E / C) * ti**beta
            #Округление позволяет кэшировать повторяющиеся вызовы
            ml = mittag_leffler_E_beta(round(z, 10), round(beta, 10))
            creep_factor.append(1.0 - ml)

    creep_factor = np.asarray(creep_factor)
    return creep_factor[:, None] * spatial[None, :]


#Синтетический эксперимент
rng = np.random.default_rng(7)
x = np.linspace(0, L, 21)
times = np.array([10., 60., 300., 1200., 3600.])  #секунды
loads = np.array([200., 400., 600.])               #Н
noise_sd = 1.5e-4                                  #0.15 мм

rows = []
observations = []

for P in loads:
    clean = fractional_kelvin_voigt_deflection(
        x, times, P, E_true, C_true, beta_true
    )

    noisy = clean + rng.normal(0, noise_sd, size=clean.shape)

    for ti, t in enumerate(times):
        for xi, position in enumerate(x):
            rows.append((P, t, position))
            observations.append(noisy[ti, xi])

data = np.asarray(rows)
y_obs = np.asarray(observations)

def predict(params):
    E, C, beta = params
    predicted = []

    for P, t, position in data:
        value = fractional_kelvin_voigt_deflection(
            x=np.array([position]),
            t=np.array([t]),
            P=P,
            E=E,
            C=C,
            beta=beta
        )[0, 0]
        predicted.append(value)

    return np.asarray(predicted)

def residuals(params):
    return predict(params) - y_obs

fit = least_squares(
    residuals,
    x0=[2.0e9, 1.0e10, 0.3],
    bounds=(
        [1e7, 1e6, 0.01],
        [5e10, 1e14, 0.99]
    ),
    x_scale="jac"
)

E_est, C_est, beta_est = fit.x

print(f"E estimate:    {E_est / 1e9:.3f} GPa")
print(f"C estimate:    {C_est:.4g} Pa·s^{beta_est:.3f}")
print(f"beta estimate: {beta_est:.3f}")

def creep_factor(t, E, C, beta):
    #Нормированный временной отклик fractional Kelvin–Voigt
    t = np.asarray(t, dtype=float)
    result = np.zeros_like(t)

    for i, ti in enumerate(t):
        if ti <= 0:
            result[i] = 0.0
        else:
            z = -(E / C) * ti**beta
            ml = mittag_leffler_E_beta(round(z, 10), round(beta, 10))
            result[i] = 1.0 - ml

    return result

#Время указано в минутах, нагрузка — в ньютонах
#Каждая пара: (время изменения, новая суммарная нагрузка)
#Последнее значение 0 означает полное снятие нагрузки
load_history_min = [
    (0,  300),
    (20, 600),
    (40, 400),
    (60, 0),
    (75, 0),
]

total_time_min = 90

#Переводим историю нагрузки в секунды
load_history = [
    (minute * 60, load)
    for minute, load in load_history_min
]


def load_history_deflection(
    x, t, load_history, E, C, beta, L=L, I=I, modes=401
):
    """
    Прогиб просто опёртой балки с центральной нагрузкой,
    меняющейся ступенчато во времени.

    load_history: список (время_изменения_в_секундах, новая_нагрузка_в_Н).
    Нагрузка после изменения остаётся постоянной до следующего события.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)

    if E <= 0 or C <= 0:
        raise ValueError("E и C должны быть положительными.")
    if not (0 < beta < 1):
        raise ValueError("beta должен быть между 0 и 1.")
    if any(time < 0 for time, _ in load_history):
        raise ValueError("Время изменения нагрузки не может быть отрицательным.")

    #Упорядочим события и преобразуем новую нагрузку
    #в последовательность приращений ΔP
    events = sorted(load_history, key=lambda item: item[0])
    increments = []
    previous_load = 0.0

    for event_time, new_load in events:
        delta_load = new_load - previous_load
        increments.append((event_time, delta_load))
        previous_load = new_load

    #Пространственная часть ответа на нагрузку 1 Н
    n = np.arange(1, modes + 1, dtype=float)
    odd = (n % 2 == 1)
    k = n[odd] * np.pi / L

    unit_load_shape = (
        1.0 / (E * I * L)
        * np.sin(k[:, None] * x[None, :])
        * np.sin(n[odd, None] * np.pi / 2)
        / k[:, None]**4
    ).sum(axis=0)

    #Суммируем отклик на каждое изменение нагрузки
    total_time_response = np.zeros(t.size)

    for event_time, delta_load in increments:
        elapsed = np.maximum(t - event_time, 0.0)
        active = t >= event_time

        response = creep_factor(elapsed, E, C, beta)
        total_time_response += delta_load * response * active

    return total_time_response[:, None] * unit_load_shape[None, :]


#Параметры модели, полученные при подгонке
E_est, C_est, beta_est = fit.x

#Сетка времени для графиков
t_plot_min = np.linspace(0, total_time_min, 361)
t_plot_sec = t_plot_min * 60

x_plot = np.linspace(0, L, 101)
center_x = L / 2

#Рассчитываем прогиб в центре и вдоль полки.
center_deflection = load_history_deflection(
    x=np.array([center_x]),
    t=t_plot_sec,
    load_history=load_history,
    E=E_est,
    C=C_est,
    beta=beta_est
)[:, 0]

profiles = load_history_deflection(
    x=x_plot,
    t=t_plot_sec,
    load_history=load_history,
    E=E_est,
    C=C_est,
    beta=beta_est
)

#Ступенчатая функция нагрузки для графика.
history_minutes = np.array([time / 60 for time, _ in load_history])
history_loads = np.array([load for _, load in load_history])

#Добавим начальное значение для наглядного отображения t=0.
if history_minutes[0] == 0:
    plot_load_times = history_minutes
    plot_load_values = history_loads
else:
    plot_load_times = np.insert(history_minutes, 0, 0)
    plot_load_values = np.insert(history_loads, 0, 0)

fig, axes = plt.subplots(2, 1, figsize=(11, 11), sharex=True)

#1. История нагрузки
axes[0].step(
    plot_load_times,
    plot_load_values,
    where="post",
    color="darkorange",
    linewidth=2
)
axes[0].set_ylabel("Нагрузка, Н")
axes[0].set_title("Изменение нагрузки во времени")
axes[0].grid(True, alpha=0.3)

#2. Прогиб середины
axes[1].plot(
    t_plot_min,
    center_deflection * 1000,
    color="navy",
    linewidth=2
)
axes[1].set_ylabel("Прогиб середины, мм")
axes[1].set_title("Реакция полки на ступенчатую нагрузку")
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("load_history_and_center_deflection.png", dpi=200, bbox_inches="tight")

#Отдельный график формы полки — независим от остальных графиков
fig_shape, ax_shape = plt.subplots(figsize=(10, 5))

snapshot_minutes = [10, 30, 50, 60, 70, 90]

for minute in snapshot_minutes:
    index = np.argmin(np.abs(t_plot_min - minute))
    ax_shape.plot(
        x_plot,
        profiles[index] * 1000,
        label=f"{minute} мин"
    )

#Линия полки без прогиба
ax_shape.plot(
    [0, L],
    [0, 0],
    color="black",
    linewidth=1.5,
    linestyle="--",
    label="Без прогиба"
)

ax_shape.set_xlim(0, L)
ax_shape.set_xticks(np.linspace(0, L, 7))
ax_shape.margins(x=0)
ax_shape.set_xlabel("Координата вдоль полки, м")
ax_shape.set_ylabel("Прогиб, мм")
ax_shape.set_title("Форма полки в выбранные моменты")
ax_shape.grid(True, alpha=0.3)
ax_shape.legend(title="Время", ncol=2)

fig_shape.tight_layout()
fig_shape.savefig("beam_profiles.png", dpi=200, bbox_inches="tight")
plt.show()

#Численные результаты подгонки и прогиба
fit_rmse = np.sqrt(np.mean(fit.fun**2))

print(f"E estimate:    {E_est / 1e9:.3f} GPa")
print(f"C estimate:    {C_est:.4g} Pa·s^{beta_est:.3f}")
print(f"beta estimate: {beta_est:.3f}")
print(f"RMSE подгонки: {fit_rmse:.6g} м")

result_rows = [
    {
        "quantity": "E_est",
        "time_min": "",
        "value": E_est,
        "unit": "Pa",
    },
    {
        "quantity": "C_est",
        "time_min": "",
        "value": C_est,
        "unit": f"Pa*s^{beta_est:.6g}",
    },
    {
        "quantity": "beta_est",
        "time_min": "",
        "value": beta_est,
        "unit": "1",
    },
    {
        "quantity": "fit_RMSE",
        "time_min": "",
        "value": fit_rmse,
        "unit": "m",
    },
]

print("\nПрогиб в середине полки:")
for minute, _ in load_history_min:
    index = np.argmin(np.abs(t_plot_min - minute))
    deflection_mm = center_deflection[index] * 1000

    print(f"{minute:>2} мин: {deflection_mm:.4f} мм")
    result_rows.append({
        "quantity": "center_deflection",
        "time_min": minute,
        "value": center_deflection[index],
        "unit": "m",
    })

with open("beam_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["quantity", "time_min", "value", "unit"],
    )
    writer.writeheader()
    writer.writerows(result_rows)

print("\nСохранены файлы:")
print("- load_history_and_center_deflection.png")
print("- beam_profiles.png")
print("- beam_results.csv")
