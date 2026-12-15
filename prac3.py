import numpy as np
import sys
import time
import pandas as pd
from tqdm import tqdm
from scipy.optimize import curve_fit
from scipy.linalg import solve
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

np.random.seed(100)

teta_true = np.array([5.0, 0.15, 2.5, 1.0])
teta_init_good = teta_true * (1.0 + np.random.uniform(-0.2, 0.2, size=len(teta_true)))
teta_init_bad = [1, 1, 1, 1]
N = 100
x_data = np.linspace(0, 10, N)


def f(x, teta):
    A, alpha, omega, B = teta
    return A * np.exp(-alpha * x) * np.cos(omega * x) + B


noise = np.random.normal(0, 1.0, N)
y_data = f(x_data, teta_true) + noise


def r(teta, x, y):
    return y - f(x, teta)


def loss_func(theta, x, y):
    return 0.5 * np.sum(r(theta, x, y) ** 2)


def jacobian(teta, x):
    A, alpha, omega, B = teta
    N = len(x)
    J = np.zeros((N, 4))
    for i in range(N):
        xi = x[i]
        E = np.exp(-alpha * xi)
        C = np.cos(omega * xi)
        S = np.sin(omega * xi)
        J[i, 0] = -E * C
        J[i, 1] = A * xi * E * C
        J[i, 2] = A * xi * E * S
        J[i, 3] = -1.0
    return J


def gradient(teta_init, x, y, eta=0.001, max_iter=10000, eps=1e-3):
    teta = teta_init.copy()
    loss_history = []
    pbar = tqdm(range(max_iter), desc="GD (пост. шаг)", leave=False, file=sys.stdout, mininterval=1.0)
    for k in pbar:
        loss_history.append(loss_func(teta, x, y))
        res = r(teta, x, y)
        J = jacobian(teta, x)
        grad = np.dot(J.T, res)
        if np.linalg.norm(grad) < eps:
            pbar.close()
            print(f"GD (пост. шаг): сходимость на итерации {k} (||grad|| = {np.linalg.norm(grad):.2e})")
            break
        teta = teta - eta * grad
    else:
        pbar.close()
        print(f"GD (пост. шаг): достигнут лимит итераций ({max_iter}), сходимость не достигнута.")
    return teta, loss_history


def gradient_armijo(teta_init, x, y, max_iter=10000, eps=1e-4):
    teta = teta_init.copy()
    loss_history = []
    eta = 1.0
    c = 1e-4
    beta = 0.5
    pbar = tqdm(range(max_iter), desc="GD (Армихо)", leave=False, file=sys.stdout, mininterval=1.0)
    for k in pbar:
        current_loss = loss_func(teta, x, y)
        loss_history.append(current_loss)
        res = r(teta, x, y)
        J = jacobian(teta, x)
        grad = np.dot(J.T, res)
        if np.linalg.norm(grad) < eps:
            pbar.close()
            print(f"GD (Армихо): сходимость на итерации {k} (||grad|| = {np.linalg.norm(grad):.2e})")
            break
        eta_cur = eta
        while True:
            teta_new = teta - eta_cur * grad
            new_loss = loss_func(teta_new, x, y)
            if new_loss <= current_loss - c * eta_cur * np.dot(grad, grad):
                break
            eta_cur *= beta
            if eta_cur < 1e-14:
                pbar.close()
                print(f"GD (Армихо): шаг слишком мал на итерации {k}. Остановка.")
                return teta, loss_history
        teta = teta_new
    else:
        pbar.close()
        print(f"GD (Армихо): достигнут лимит итераций ({max_iter})")
    return teta, loss_history


def levenberg_marquardt(teta_init, x, y, max_iter=1000, eps=1e-8, lam=1e-2, nu=10.0, max_lambda_tries=50):
    teta = teta_init.copy()
    loss_history = [loss_func(teta, x, y)]
    pbar = tqdm(range(max_iter), desc="LM-метод", leave=False, file=sys.stdout, mininterval=1.0)
    for k in pbar:
        res = r(teta, x, y)
        J = jacobian(teta, x)
        grad = np.dot(J.T, res)
        if np.linalg.norm(grad) < eps:
            pbar.close()
            print(f"LM: сходимость на итерации {k} (||grad|| = {np.linalg.norm(grad):.2e})")
            break
        JTJ = J.T @ J
        D = np.diag(np.diag(JTJ))
        delta = np.zeros_like(teta)
        for _ in range(max_lambda_tries):
            try:
                delta = solve(JTJ + lam * D, grad)
            except np.linalg.LinAlgError:
                lam *= nu
                continue
            teta_new = teta - delta
            if loss_func(teta_new, x, y) < loss_history[-1]:
                teta = teta_new
                lam /= nu
                break
            else:
                lam *= nu
        else:
            pbar.close()
            print(f"LM: не удалось улучшить L на итерации {k}, остановка")
            break
        loss_history.append(loss_func(teta, x, y))
        if np.linalg.norm(delta) < eps:
            pbar.close()
            print(f"LM: сходимость по ||delta|| на итерации {k} (||delta|| = {np.linalg.norm(delta):.2e})")
            break
    else:
        pbar.close()
        print(f"LM: достигнут лимит итераций ({max_iter})")
    return teta, loss_history


# =====================================
# ЗАПУСК
# =====================================
print("--- ХОРОШЕЕ НАЧАЛЬНОЕ ПРИБЛИЖЕНИЕ ---")
start = time.time()
teta_gd, loss_gd = gradient(teta_init_good, x_data, y_data)
time_gd = time.time() - start

start = time.time()
teta_armijo, loss_armijo = gradient_armijo(teta_init_good, x_data, y_data)
time_armijo = time.time() - start

start = time.time()
teta_lm, loss_lm = levenberg_marquardt(teta_init_good, x_data, y_data)
time_lm = time.time() - start

print(f"\nВремя GD: {time_gd:.2f} сек.")
print(f"Время Армихо: {time_armijo:.2f} сек.")
print(f"Время LM: {time_lm:.2f} сек.\n")

# Визуализация
plt.figure(figsize=(16, 10))

# --- 1. Сглаживание (все линии вместе) ---
plt.subplot(2, 2, 1)
plt.scatter(x_data, y_data, color='gray', alpha=0.4, label='Данные', s=15)
plt.plot(x_data, f(x_data, teta_true), 'k--', linewidth=2, label='Истина')
plt.plot(x_data, f(x_data, teta_gd), 'r-', linewidth=2, label='GD (пост. шаг)')
plt.plot(x_data, f(x_data, teta_armijo), 'g-', linewidth=2, label='GD (Армихо)')
plt.plot(x_data, f(x_data, teta_lm), 'b-', linewidth=2, label='LM')
plt.title('Сглаживание данных')
plt.xlabel('x (дни)')
plt.ylabel('y (продажи)')
plt.legend(loc='upper right', fontsize='small')

# --- 2. Сходимость: GD (постоянный шаг) ---
plt.subplot(2, 2, 2)
plt.plot(loss_gd[::10], 'r-', linewidth=0.8)
plt.yscale('log')
plt.xlim(0, 500)
plt.ylim(40, 250)
plt.title('GD (постоянный шаг): не сошелся')
plt.xlabel('Итерация (каждая 10-я)')
plt.ylabel('L(θ) (log scale)')

plt.subplot(2, 2, 3)
plt.plot(loss_armijo, 'g-')
plt.xlim(0, 3000)
plt.ylim(45, 80)
plt.title('GD (Армихо)')
plt.xlabel('Итерация')
plt.ylabel('L(θ)')

plt.subplot(2, 2, 4)
plt.plot(loss_lm, 'b-', marker='o', markersize=4)
plt.yscale('log')
plt.xlim(0, 15)
plt.ylim(48, 70)
plt.title('Левенберг-Марквардт')
plt.xlabel('Итерация')
plt.ylabel('L(θ)')

# Увеличиваем отступы между графиками, чтобы подписи не налезали
plt.subplots_adjust(hspace=0.4, wspace=0.3)
plt.show()

# Таблица (хорошее приближение)
data = {
    'Метрика': [
        'Кол-во итераций',
        'Время (с)',
        'Итоговое L(θ)',
        'A',
        'α',
        'ω',
        'B'
    ],
    'Градиентный спуск': [
        len(loss_gd),
        round(time_gd, 2),
        round(loss_gd[-1], 2),
        round(teta_gd[0], 4),
        round(teta_gd[1], 4),
        round(teta_gd[2], 4),
        round(teta_gd[3], 4)
    ],
    'Левенберг–Марквардт': [
        len(loss_lm),
        round(time_lm, 2),
        round(loss_lm[-1], 2),
        round(teta_lm[0], 4),
        round(teta_lm[1], 4),
        round(teta_lm[2], 4),
        round(teta_lm[3], 4)
    ]
}
df = pd.DataFrame(data).set_index('Метрика')
print("\n" + "=" * 60)
print("ТАБЛИЦА СРАВНЕНИЯ МЕТОДОВ (ХОРОШЕЕ ПРИБЛИЖЕНИЕ)")
print("=" * 60)
print(df.to_string())
print("=" * 60)

# Плохое приближение
print("\n" + "=" * 60)
print("ЗАПУСК С ПЛОХИМ НАЧАЛЬНЫМ ПРИБЛИЖЕНИЕМ [1, 1, 1, 1]")
print("=" * 60)

teta_gd_bad, loss_gd_bad = gradient(teta_init_bad, x_data, y_data)
teta_armijo_bad, loss_armijo_bad = gradient_armijo(teta_init_bad, x_data, y_data)
teta_lm_bad, loss_lm_bad = levenberg_marquardt(teta_init_bad, x_data, y_data)

print("\n" + "=" * 60)
print("РЕЗУЛЬТАТЫ С ПЛОХИМ СТАРТОМ")
print("=" * 60)

data_bad = {
    'Метрика': ['Итерации', 'Итоговое L(θ)', 'A', 'α', 'ω', 'B'],
    'GD (пост. шаг)': [
        len(loss_gd_bad),
        round(loss_gd_bad[-1], 4),
        round(teta_gd_bad[0], 4),
        round(teta_gd_bad[1], 4),
        round(teta_gd_bad[2], 4),
        round(teta_gd_bad[3], 4)
    ],
    'GD (Армихо)': [
        len(loss_armijo_bad),
        round(loss_armijo_bad[-1], 4),
        round(teta_armijo_bad[0], 4),
        round(teta_armijo_bad[1], 4),
        round(teta_armijo_bad[2], 4),
        round(teta_armijo_bad[3], 4)
    ],
    'LM-метод': [
        len(loss_lm_bad),
        round(loss_lm_bad[-1], 4),
        round(teta_lm_bad[0], 4),
        round(teta_lm_bad[1], 4),
        round(teta_lm_bad[2], 4),
        round(teta_lm_bad[3], 4)
    ]
}

df_bad = pd.DataFrame(data_bad).set_index('Метрика')

print(df_bad.to_string())
print("-" * 60)
print(f"Истинные параметры: [5.0, 0.15, 2.5, 1.0]")
print("=" * 60)


# =====================================
# ЧАСТЬ В
# =====================================

def f_trend(x, teta):
    A, alpha, omega, B, C = teta
    return A * np.exp(-alpha * x) * np.cos(omega * x) + B + C * x


def jacobian_trend(teta, x):
    A, alpha, omega, B, C = teta
    N = len(x)
    J = np.zeros((N, 5))  # теперь 5 столбцов (добавили C)
    for i in range(N):
        xi = x[i]
        E = np.exp(-alpha * xi)
        C_ = np.cos(omega * xi)
        S = np.sin(omega * xi)
        J[i, 0] = -E * C_
        J[i, 1] = A * xi * E * C_
        J[i, 2] = A * xi * E * S
        J[i, 3] = -1.0
        J[i, 4] = -xi  # производная по C
    return J


# =====================================
# ИССЛЕДОВАТЕЛЬСКАЯ ЧАСТЬ: ТРЕНД + РЕГУЛЯРИЗАЦИЯ
# =====================================

# --- 1. Универсальные функции (работают для 4 и 5 параметров) ---

def gradient_univ(teta_init, x, y, f_func, jac_func, eta=0.001, max_iter=10000, eps=1e-3):
    teta = teta_init.copy()
    loss_history = []
    for k in range(max_iter):
        res = y - f_func(x, teta)
        loss_history.append(0.5 * np.sum(res ** 2))
        J = jac_func(teta, x)
        grad = np.dot(J.T, res)
        if np.linalg.norm(grad) < eps:
            print(f"GD: сходимость на итерации {k}")
            break
        teta = teta - eta * grad
    else:
        print(f"GD: достигнут лимит итераций ({max_iter})")
    return teta, loss_history


def levenberg_marquardt_univ(teta_init, x, y, f_func, jac_func, max_iter=1000, eps=1e-8, lam=1e-2, nu=10.0,
                             max_lambda_tries=50):
    teta = teta_init.copy()
    res = y - f_func(x, teta)
    loss_history = [0.5 * np.sum(res ** 2)]
    for k in range(max_iter):
        res = y - f_func(x, teta)
        J = jac_func(teta, x)
        grad = np.dot(J.T, res)
        if np.linalg.norm(grad) < eps:
            print(f"LM: сходимость на итерации {k}")
            break
        JTJ = J.T @ J
        D = np.diag(np.diag(JTJ))
        delta = np.zeros_like(teta)
        for _ in range(max_lambda_tries):
            try:
                delta = solve(JTJ + lam * D, grad)
            except np.linalg.LinAlgError:
                lam *= nu
                continue
            teta_new = teta - delta
            new_res = y - f_func(x, teta_new)
            new_loss = 0.5 * np.sum(new_res ** 2)
            if new_loss < loss_history[-1]:
                teta = teta_new
                lam /= nu
                break
            else:
                lam *= nu
        else:
            print(f"LM: не удалось улучшить L на итерации {k}")
            break
        res = y - f_func(x, teta)
        loss_history.append(0.5 * np.sum(res ** 2))
        if np.linalg.norm(delta) < eps:
            print(f"LM: сходимость по ||delta|| на итерации {k}")
            break
    else:
        print(f"LM: достигнут лимит итераций ({max_iter})")
    return teta, loss_history


def gradient_armijo_univ(teta_init, x, y, f_func, jac_func, max_iter=10000, eps=1e-4):
    teta = teta_init.copy()
    loss_history = []
    eta = 1.0
    c = 1e-4
    beta = 0.5
    for k in range(max_iter):
        res = y - f_func(x, teta)
        current_loss = 0.5 * np.sum(res ** 2)
        loss_history.append(current_loss)
        J = jac_func(teta, x)
        grad = np.dot(J.T, res)
        if np.linalg.norm(grad) < eps:
            print(f"GD (Армихо): сходимость на итерации {k}")
            break
        eta_cur = eta
        while True:
            teta_new = teta - eta_cur * grad
            new_res = y - f_func(x, teta_new)
            new_loss = 0.5 * np.sum(new_res ** 2)
            if new_loss <= current_loss - c * eta_cur * np.dot(grad, grad):
                break
            eta_cur *= beta
            if eta_cur < 1e-14:
                print(f"GD (Армихо): шаг слишком мал на итерации {k}")
                return teta, loss_history
        teta = teta_new
    else:
        print(f"GD (Армихо): достигнут лимит итераций ({max_iter})")
    return teta, loss_history


# --- 2. Запуск для модели с трендом ---
print("\n" + "=" * 60)
print("МОДЕЛЬ С ТРЕНДОМ")
print("=" * 60)

teta_true_trend = np.array([5.0, 0.15, 2.5, 1.0, 0.1])
y_data_trend = f_trend(x_data, teta_true_trend) + noise
teta_init_trend = teta_true_trend * (1.0 + np.random.uniform(-0.2, 0.2, size=5))

start = time.time()
teta_gd_trend, loss_gd_trend = gradient_univ(teta_init_trend, x_data, y_data_trend, f_trend, jacobian_trend)
time_gd_trend = time.time() - start

start = time.time()
teta_armijo_trend, loss_armijo_trend = gradient_armijo_univ(teta_init_trend, x_data, y_data_trend, f_trend,
                                                            jacobian_trend)
time_armijo_trend = time.time() - start

start = time.time()
teta_lm_trend, loss_lm_trend = levenberg_marquardt_univ(teta_init_trend, x_data, y_data_trend, f_trend, jacobian_trend)
time_lm_trend = time.time() - start

# Сравнение параметров
print("\nПараметры модели с трендом:")
print(f"Истина:   {np.round(teta_true_trend, 4)}")
print(f"GD:       {np.round(teta_gd_trend, 4)}")
print(f"Армихо:   {np.round(teta_armijo_trend, 4)}")
print(f"LM:       {np.round(teta_lm_trend, 4)}")

# Число обусловленности
J_orig = jacobian(teta_lm, x_data)
cond_orig = np.linalg.cond(J_orig.T @ J_orig)

J_trend = jacobian_trend(teta_lm_trend, x_data)
cond_trend = np.linalg.cond(J_trend.T @ J_trend)

print("\n--- Число обусловленности матрицы J^T J ---")
print(f"Исходная модель: {cond_orig:.2e}")
print(f"Модель с трендом: {cond_trend:.2e}")

if cond_trend > cond_orig:
    print("Вывод: добавление тренда ухудшило обусловленность (корреляция B и C)")
else:
    print("Вывод: обусловленность не ухудшилась")

# Регуляризация
print("\n" + "=" * 60)
print("РЕГУЛЯРИЗАЦИЯ: L_reg = L + (lambda/2) * ||theta||^2")
print("=" * 60)


def loss_func_reg(theta, x, y, lam_reg=1.0):
    return 0.5 * np.sum((y - f_trend(x, theta)) ** 2) + (lam_reg / 2) * np.sum(theta ** 2)


def gradient_reg(teta_init, x, y, f_func, jac_func, lam_reg=1.0, eta=0.001, max_iter=10000, eps=1e-3):
    teta = teta_init.copy()
    loss_history = []
    for k in range(max_iter):
        res = y - f_func(x, teta)
        loss_history.append(0.5 * np.sum(res ** 2) + (lam_reg / 2) * np.sum(teta ** 2))
        J = jac_func(teta, x)
        grad = np.dot(J.T, res) + lam_reg * teta
        if np.linalg.norm(grad) < eps:
            print(f"GD (рег): сходимость на итерации {k}")
            break
        teta = teta - eta * grad
        if not np.all(np.isfinite(teta)):
            print("GD (рег): разошелся (inf/nan)")
            break
    else:
        print(f"GD (рег): достигнут лимит итераций ({max_iter})")
    return teta, loss_history


def gradient_armijo_reg(teta_init, x, y, f_func, jac_func, lam_reg=1.0, max_iter=10000, eps=1e-4):
    teta = teta_init.copy()
    loss_history = []
    eta = 1.0
    c = 1e-4
    beta = 0.5
    for k in range(max_iter):
        res = y - f_func(x, teta)
        current_loss = 0.5 * np.sum(res ** 2) + (lam_reg / 2) * np.sum(teta ** 2)
        loss_history.append(current_loss)
        J = jac_func(teta, x)
        grad = np.dot(J.T, res) + lam_reg * teta
        if np.linalg.norm(grad) < eps:
            print(f"GD (Армихо, рег): сходимость на итерации {k}")
            break
        eta_cur = eta
        while True:
            teta_new = teta - eta_cur * grad
            new_res = y - f_func(x, teta_new)
            new_loss = 0.5 * np.sum(new_res ** 2) + (lam_reg / 2) * np.sum(teta_new ** 2)
            if new_loss <= current_loss - c * eta_cur * np.dot(grad, grad):
                break
            eta_cur *= beta
            if eta_cur < 1e-14:
                print(f"GD (Армихо, рег): шаг слишком мал на итерации {k}")
                return teta, loss_history
        teta = teta_new
    else:
        print(f"GD (Армихо, рег): достигнут лимит итераций ({max_iter})")
    return teta, loss_history


def levenberg_marquardt_reg(teta_init, x, y, f_func, jac_func, lam_reg=1.0, max_iter=1000, eps=1e-8, lam=1e-2, nu=10.0):
    teta = teta_init.copy()
    res = y - f_func(x, teta)
    loss_history = [0.5 * np.sum(res ** 2) + (lam_reg / 2) * np.sum(teta ** 2)]
    for k in range(max_iter):
        teta_old = teta.copy()
        res = y - f_func(x, teta)
        J = jac_func(teta, x)

        if not np.all(np.isfinite(res)) or not np.all(np.isfinite(J)):
            print(f"LM (рег): inf/nan в данных на итерации {k}, остановка")
            break

        grad = np.dot(J.T, res) + lam_reg * teta

        if not np.all(np.isfinite(grad)):
            print(f"LM (рег): inf/nan в градиенте на итерации {k}, остановка")
            break

        if np.linalg.norm(grad) < eps:
            break

        JTJ = J.T @ J
        D = np.diag(np.diag(JTJ))
        delta = np.zeros_like(teta)

        for _ in range(50):
            matrix = JTJ + lam * D + lam_reg * np.eye(len(teta))

            if not np.all(np.isfinite(matrix)):
                print(f"LM (рег): inf/nan в матрице на итерации {k}, остановка")
                return teta_old, loss_history

            try:
                delta = solve(matrix, grad)
            except (np.linalg.LinAlgError, ValueError):
                lam *= nu
                continue

            teta_new = teta - delta

            if not np.all(np.isfinite(teta_new)):
                lam *= nu
                teta = teta_old
                continue

            new_res = y - f_func(x, teta_new)
            new_loss = 0.5 * np.sum(new_res ** 2) + (lam_reg / 2) * np.sum(teta_new ** 2)

            if new_loss < loss_history[-1]:
                teta = teta_new
                lam /= nu
                break
            else:
                lam *= nu
                teta = teta_old
        else:
            print(f"LM (рег): не удалось улучшить L на итерации {k}")
            break

        res = y - f_func(x, teta)
        loss_history.append(0.5 * np.sum(res ** 2) + (lam_reg / 2) * np.sum(teta ** 2))

        if np.linalg.norm(delta) < eps:
            print(f"LM (рег): сходимость по ||delta|| на итерации {k}")
            break
    else:
        print(f"LM (рег): достигнут лимит итераций ({max_iter})")
    return teta, loss_history


lam_reg_val = 0.1  # уменьшили
print(f"\nЗапуск с lam_reg = {lam_reg_val}...")

teta_gd_reg, _ = gradient_reg(teta_init_trend, x_data, y_data_trend, f_trend, jacobian_trend, lam_reg=lam_reg_val)
teta_armijo_reg, _ = gradient_armijo_reg(teta_init_trend, x_data, y_data_trend, f_trend, jacobian_trend,
                                         lam_reg=lam_reg_val)
teta_lm_reg, _ = levenberg_marquardt_reg(teta_init_trend, x_data, y_data_trend, f_trend, jacobian_trend,
                                         lam_reg=lam_reg_val)

print(f"\nИстина:                 {np.round(teta_true_trend, 4)}")
print(f"GD без рег:             {np.round(teta_gd_trend, 4)}")
print(f"GD с рег:               {np.round(teta_gd_reg, 4)}")
print(f"Армихо без рег:         {np.round(teta_armijo_trend, 4)}")
print(f"Армихо с рег:           {np.round(teta_armijo_reg, 4)}")
print(f"LM без рег:             {np.round(teta_lm_trend, 4)}")
print(f"LM с рег:               {np.round(teta_lm_reg, 4)}")

print(f"\n||theta|| без рег: GD={np.linalg.norm(teta_gd_trend):.4f}, "
      f"Армихо={np.linalg.norm(teta_armijo_trend):.4f}, "
      f"LM={np.linalg.norm(teta_lm_trend):.4f}")
print(f"||theta|| с рег:   GD={np.linalg.norm(teta_gd_reg):.4f}, "
      f"Армихо={np.linalg.norm(teta_armijo_reg):.4f}, "
      f"LM={np.linalg.norm(teta_lm_reg):.4f}")