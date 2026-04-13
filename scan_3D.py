import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import json
from tqdm import tqdm
from utils_3d import (load_tiff_3d, save_tiff_3d, propagate_3d,
                      blur_3d, transform_p_3d,
                      generate_noisy_image_3d, compute_loss_3d,
                      save_config, load_config)

def scalar_transform_p(val, x0, x1, y1, smooth=False):
    """Применяет преобразование p -> p' к скалярному значению val."""
    if val <= x0:
        if x0 > 0:
            return (0.5972 / x0) * val
        else:
            return 0.0
    if smooth:
        from scipy.interpolate import PchipInterpolator
        x_pts = np.array([x0, x1, 1.0])
        y_pts = np.array([0.5972, y1, 1.0])
        interp = PchipInterpolator(x_pts, y_pts)
        return interp(val)
    else:
        if val <= x1:
            if x1 > x0:
                slope = (y1 - 0.5972) / (x1 - x0)
                return 0.5972 + slope * (val - x0)
            else:
                return 0.5972
        else:
            if 1 - x1 > 0:
                slope = (1 - y1) / (1 - x1)
                return y1 + slope * (val - x1)
            else:
                return y1

def generate_points_in_triangle(x0, S):
    points = []
    A = np.array([x0, 0.5972])
    B = np.array([1.0, 0.5972])
    C = np.array([x0, 1.0])
    for _ in range(S):
        u, v = np.random.rand(2)
        if u + v > 1:
            u = 1 - u
            v = 1 - v
        point = A + u * (B - A) + v * (C - A)
        x1, y1 = point[0], point[1]
        if x1 <= x0 or y1 <= 0.5972 or y1 >= 1.0 or x1 >= 1.0:
            continue
        points.append((x1, y1))
    while len(points) < S:
        u, v = np.random.rand(2)
        if u + v > 1:
            u = 1 - u
            v = 1 - v
        point = A + u * (B - A) + v * (C - A)
        x1, y1 = point[0], point[1]
        if x1 > x0 and y1 > 0.5972 and y1 < 1.0 and x1 < 1.0:
            points.append((x1, y1))
    return points

def mean_in_patch(lat, point, radius=1):
    x, y, z = point
    z_dim, y_dim, x_dim = lat.shape
    x0 = max(0, x - radius)
    x1 = min(x_dim, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(y_dim, y + radius + 1)
    z0 = max(0, z - radius)
    z1 = min(z_dim, z + radius + 1)
    patch = lat[z0:z1, y0:y1, x0:x1]
    nonzero = patch[patch > 0]
    return np.mean(nonzero) if len(nonzero) else 0.0

def main():
    parser = argparse.ArgumentParser(description='3D сканирование по параметрам с ключевыми точками')
    parser.add_argument('input', help='путь к исходному 3D TIFF')
    parser.add_argument('--config', required=True, help='путь к файлу конфигурации (прямоугольник и точки)')
    parser.add_argument('--sigma', type=float, required=True, help='параметр гауссова размытия')
    parser.add_argument('--scan-repeats', type=int, default=1, help='количество повторностей для каждого набора')
    
    parser.add_argument('--x0-min', type=float, default=0.0, help='минимальное x0')
    parser.add_argument('--x0-max', type=float, default=0.5972, help='максимальное x0')
    parser.add_argument('--x0-steps', type=int, default=10, help='число шагов по x0')
    
    parser.add_argument('--S', type=int, default=50, help='количество случайных точек (x1,y1) для каждого x0')
    
    parser.add_argument('--output', help='базовое имя для выходных файлов (без расширения)')
    parser.add_argument('--smooth', action='store_true', help='использовать сглаженную кривую p(p)')
    args = parser.parse_args()

    os.makedirs('data', exist_ok=True)

    # ---------- Загрузка и нормализация размерности ----------
    img = load_tiff_3d(args.input)
    print(f"Изображение загружено, исходная размерность: {img.shape}")

    # Приводим к 3D (добавляем ось Z, если нужно)
    if img.ndim == 2:
        print("Обнаружено 2D-изображение: добавляю ось Z (превращаю в 3D с одним слоем).")
        img = img[np.newaxis, :, :]  # (1, y, x)
    
    elif img.ndim != 3:
        raise ValueError(f"Изображение должно быть 2D или 3D, а имеет {img.ndim} измерения")

    

    z_dim, y_dim, x_dim = img.shape
    print(f"Размер для обработки: {img.shape} (z, y, x)")

    if y_dim != x_dim:
        raise ValueError("Изображение должно быть квадратным по XY")

    # ---------- Загрузка конфигурации ----------
    stim_rect, points = load_config(args.config)
    print(f"Загружен прямоугольник: {stim_rect}")
    print(f"Загружено точек: {len(points)}")

    # Корректировка для 2D (z_dim == 1)
    if z_dim == 1:
        xmin, xmax, ymin, ymax, zmin, zmax = stim_rect
        if zmin != 0 or zmax != 0:
            print(f"Предупреждение: для 2D-изображения z-координаты прямоугольника игнорируются, используется zmin=0, zmax=0")
            stim_rect = (xmin, xmax, ymin, ymax, 0, 0)
        # Корректируем точки
        new_points = []
        for (x, y, z) in points:
            if z != 0:
                print(f"Предупреждение: точка ({x},{y},{z}) имеет z={z}, но изображение 2D; используется z=0")
                new_points.append((x, y, 0))
            else:
                new_points.append((x, y, z))
        points = new_points

    if len(points) == 0:
        raise ValueError("Нет ключевых точек в конфигурации.")

    # ---------- Исходное распространение ----------
    lat_orig = propagate_3d(img, stim_rect)
    save_tiff_3d(lat_orig, 'data/lat_original.tiff')
    print("Исходная карта LAT сохранена в data/lat_original.tiff")

    # ---------- Размытие ----------
    p = blur_3d(img, args.sigma)

    # ---------- Генерация комбинаций параметров ----------
    x0_vals = np.linspace(args.x0_min, args.x0_max, args.x0_steps)
    all_combinations = []
    for x0 in x0_vals:
        points_xy = generate_points_in_triangle(x0, args.S)
        for (x1, y1) in points_xy:
            all_combinations.append((x0, x1, y1))

    total = len(all_combinations)
    print(f"Всего комбинаций: {total}")

    results = []  # (x0, x1, y1, loss)

    # ---------- Основной цикл ----------
    for (x0, x1, y1) in tqdm(all_combinations, desc="Сканирование"):
        p_prime = transform_p_3d(p, x0, x1, y1, smooth=args.smooth)
        lat_noisy_list = []
        for rep in range(args.scan_repeats):
            noisy_img = generate_noisy_image_3d(p_prime, img.shape)
            lat_noisy = propagate_3d(noisy_img, stim_rect)
            lat_noisy_list.append(lat_noisy)
        loss = compute_loss_3d(lat_orig, lat_noisy_list, points)
        results.append((x0, x1, y1, loss))

    results = np.array(results, dtype=[('x0', float), ('x1', float), ('y1', float), ('loss', float)])
    results.sort(order='loss')

    if args.output:
        np.savez(args.output + '_all.npz',
                 x0=results['x0'], x1=results['x1'], y1=results['y1'], loss=results['loss'])
        print(f"Все результаты сохранены в {args.output}_all.npz")

    n_best = min(5, len(results))
    best = results[:n_best]
    print("\n5 лучших комбинаций:")
    for idx, (x0, x1, y1, loss) in enumerate(best):
        print(f"{idx+1}: x0={x0:.4f}, x1={x1:.4f}, y1={y1:.4f}, loss={loss:.4f}")

    # ---------- Сохраняем LAT для лучших ----------
    for idx, (x0, x1, y1, loss) in enumerate(best):
        p_prime = transform_p_3d(p, x0, x1, y1, smooth=args.smooth)
        lat_noisy_list = []
        for rep in range(args.scan_repeats):
            noisy_img = generate_noisy_image_3d(p_prime, img.shape)
            lat_noisy = propagate_3d(noisy_img, stim_rect)
            lat_noisy_list.append(lat_noisy)
        lat_noise_max = np.max(np.array(lat_noisy_list), axis=0)
        save_tiff_3d(lat_noise_max, f'data/lat_noise_best{idx+1}.tiff')

    # ---------- ОСНОВНОЙ ГРАФИК ----------
    print("\nПостроение графика всех кривых p'(p)...")
    p_vals = np.linspace(0, 1, 200)
    plt.figure(figsize=(6, 6))
    for (x0, x1, y1, loss) in results:
        p_prime = transform_p_3d(p_vals, x0, x1, y1, smooth=args.smooth)
        plt.plot(p_vals, p_prime, color='gray', alpha=0.1, linewidth=0.5)
    for (x0, x1, y1, loss) in best:
        p_prime = transform_p_3d(p_vals, x0, x1, y1, smooth=args.smooth)
        plt.plot(p_vals, p_prime, color='red', alpha=0.1, linewidth=1.0)
    plt.xlabel('p')
    plt.ylabel("p'")
    plt.title(f"Все кривые p'(p) и 5 лучших\nsmooth={args.smooth}")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('data/all_pprime_curves.png')
    plt.show()
    print("График сохранён в data/all_pprime_curves.png")

    # ---------- ГРАФИК С ПОГРЕШНОСТЯМИ ----------
    intensities_path = 'intensities.json'
    if os.path.exists(intensities_path):
        with open(intensities_path, 'r') as f:
            intensities = json.load(f)
        if len(intensities) != len(points):
            print(f"Предупреждение: количество intensities ({len(intensities)}) не равно числу точек ({len(points)}). График с погрешностями не будет построен.")
            intensities = None
    else:
        intensities = None
        print("Файл intensities.json не найден, график с погрешностями не строится.")

    if intensities is not None:
        print("\nПостроение графика p'(p) с погрешностями для 5 лучших кривых...")
        plt.figure(figsize=(8, 6))
        
        all_errors = []
        for idx, (x0, x1, y1, loss) in enumerate(best):
            p_prime = transform_p_3d(p, x0, x1, y1, smooth=args.smooth)
            lat_noisy_list = []
            for rep in range(args.scan_repeats):
                noisy_img = generate_noisy_image_3d(p_prime, img.shape)
                lat_noisy = propagate_3d(noisy_img, stim_rect)
                lat_noisy_list.append(lat_noisy)
            lat_noisy_mean = np.mean(lat_noisy_list, axis=0)
            for j, point in enumerate(points):
                mean_orig = mean_in_patch(lat_orig, point)
                mean_noisy = mean_in_patch(lat_noisy_mean, point)
                if mean_orig == 0 and mean_noisy == 0:
                    error = 0.0
                else:
                    error = abs(mean_orig - mean_noisy) / max(mean_orig, mean_noisy)
                all_errors.append(error)
        
        vmin, vmax = 0, max(all_errors) if all_errors else 1
        
        for idx, (x0, x1, y1, loss) in enumerate(best):
            p_prime_curve = transform_p_3d(p_vals, x0, x1, y1, smooth=args.smooth)
            plt.plot(p_vals, p_prime_curve, color='red', alpha=0.3, linewidth=1.0, label=f'Best {idx+1}' if idx==0 else "")
            
            p_prime = transform_p_3d(p, x0, x1, y1, smooth=args.smooth)
            lat_noisy_list = []
            for rep in range(args.scan_repeats):
                noisy_img = generate_noisy_image_3d(p_prime, img.shape)
                lat_noisy = propagate_3d(noisy_img, stim_rect)
                lat_noisy_list.append(lat_noisy)
            lat_noisy_mean = np.mean(lat_noisy_list, axis=0)
            
            x_points = []
            y_points = []
            errors = []
            for j, point in enumerate(points):
                x_val = intensities[j]
                y_val = scalar_transform_p(x_val, x0, x1, y1, smooth=args.smooth)
                x_points.append(x_val)
                y_points.append(y_val)
                
                mean_orig = mean_in_patch(lat_orig, point)
                mean_noisy = mean_in_patch(lat_noisy_mean, point)
                if mean_orig == 0 and mean_noisy == 0:
                    err = 0.0
                else:
                    err = abs(mean_orig - mean_noisy) / max(mean_orig, mean_noisy)
                errors.append(err)
            
            scatter = plt.scatter(x_points, y_points, c=errors, cmap='viridis_r',
                                  vmin=vmin, vmax=vmax, s=30, edgecolors='black', linewidth=0.5)
        
        plt.colorbar(scatter, label='Относительная ошибка LAT')
        plt.xlabel('p (интенсивность)')
        plt.ylabel("p'")
        plt.title(f"5 лучших кривых с погрешностями (smooth={args.smooth})")
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('data/pprime_curves_with_errors.png')
        plt.show()
        print("График с погрешностями сохранён в data/pprime_curves_with_errors.png")

if __name__ == "__main__":
    main()