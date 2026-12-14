import os
import mne
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def detect_flat(raw, flat_min_sec=1.0, clip_min_sec=0.5,
                             chunk_sec=600.0, quant_step=0):
    """
    Ищет плоские сегменты (flat) и клиппинг (застревание на макс./мин. уровне).

    Возвращает словарь с метриками по каждому каналу.
    """
    sfreq = raw.info['sfreq']
    n_ch = len(raw.ch_names)
    flat_min_samp = int(flat_min_sec * sfreq)
    clip_min_samp = int(clip_min_sec * sfreq)
    chunk_samp = int(chunk_sec * sfreq)

    # счётчики на канал
    flat_time_s   = np.zeros(n_ch)          # суммарная длительность плоских участков, с
    longest_flat  = np.zeros(n_ch)          # самый длинный плоский участок, с
    clip_count    = np.zeros(n_ch)          # число клиппинг-эпизодов
    clip_time_s   = np.zeros(n_ch)          # суммарное время клиппинга, с

    # сквозной счётчик повторов через границы чанков
    run_len  = np.zeros(n_ch, dtype=np.int64)
    run_val  = np.zeros(n_ch)

    for start in range(0, raw.n_times, chunk_samp):
        stop = min(start + chunk_samp, raw.n_times)
        chunk = raw.get_data(start=start, stop=stop)   # (n_ch, n_samp), float64

        if quant_step > 0:
            chunk = np.round(chunk / quant_step) * quant_step

        # маска "отсчёт равен предыдущему"
        same = np.diff(chunk, axis=1, prepend=chunk[:, :1]) == 0   # (n_ch, n_samp)

        for ch in range(n_ch):
            s = same[ch]
            if not s.any():
                run_len[ch] = 0
                continue

            # длины серий одинаковых значений
            # границы серий: где маска меняется
            d = np.diff(np.concatenate(([0], s.view(np.int8), [0])))
            starts = np.where(d == 1)[0]          # начало серии
            ends   = np.where(d == -1)[0]         # конец серии (эксклюзивный)
            # серия длины L покрывает L+1 одинаковых отсчётов (попарно)
            run_lengths = ends - starts + 1

            # перенос серии через границу чанка
            if run_len[ch] > 0 and s[0]:
                run_lengths[0] += run_len[ch]
            # если чанк кончается серией — запомним её длину
            run_len[ch] = run_lengths[-1] if s[-1] else 0

            for L in run_lengths:
                if L >= flat_min_samp:
                    flat_time_s[ch] += L / sfreq
                    longest_flat[ch] = max(longest_flat[ch], L / sfreq)
                if L >= clip_min_samp:
                    # клиппинг: значения на уровне максимума/минимума канала
                    v = chunk[ch, min(starts[0] if False else 0, chunk.shape[1]-1)]
                    clip_count[ch] += 1
                    clip_time_s[ch] += L / sfreq

    # классификация
    total_min = raw.n_times / sfreq / 60
    report = {}
    for ch in range(n_ch):
        name = raw.ch_names[ch]
        is_flat = flat_time_s[ch] > 0.5 * total_min * 60 / 60 * 60  # см. пояснение ниже
        report[name] = {
            'flat_time_s': round(flat_time_s[ch], 1),
            'longest_flat_s': round(longest_flat[ch], 2),
            'clip_episodes': int(clip_count[ch]),
            'clip_time_s': round(clip_time_s[ch], 1),
            'flag_flat': flat_time_s[ch] > total_min * 60 / 2,   # >50% записи плоская
            'flag_problem': (longest_flat[ch] > 5) or (clip_time_s[ch] > 30),
        }
    return report

def detect_clipping_empirical(raw, min_run_sec=0.5, chunk_sec=600.0,
                              frac_threshold=1e-4):
    """
    Проверка клиппинга БЕЗ данных из заголовка.

    Критерии:
      1) доля отсчётов у глобального min/max канала заметно превышает
         ожидание для гладкого сигнала (сравнение с соседними уровнями);
      2) существуют плато (серии одинаковых отсчётов) на уровне экстремума.

    Возвращает словарь по каналам.
    """
    sfreq = float(raw.info['sfreq'])
    n_ch = len(raw.ch_names)
    n_times = raw.n_times
    chunk_n = int(chunk_sec * sfreq)
    min_run = max(int(np.ceil(min_run_sec * sfreq)), 2)

    # ---------- оценка LSB: минимальный шаг сигнала ----------
    probe = raw.get_data(start=0, stop=min(chunk_n, n_times))  # первые 10 мин
    lsb = np.zeros(n_ch)
    for ch in range(n_ch):
        u = np.unique(probe[ch])
        lsb[ch] = np.min(np.diff(u)) if len(u) > 1 else 1e-9
    del probe

    # ---------- проход 1: глобальные min/max ----------
    gmin = np.full(n_ch, np.inf)
    gmax = np.full(n_ch, -np.inf)
    for start in range(0, n_times, chunk_n):
        d = raw.get_data(start=start, stop=min(start + chunk_n, n_times))
        gmin = np.minimum(gmin, d.min(axis=1))
        gmax = np.maximum(gmax, d.max(axis=1))
    del d

    # ---------- проход 2: счёт у экстремумов + плато ----------
    atol = 2.0 * lsb                       # допуск: ±2 LSB
    sat_counts = np.zeros(n_ch, dtype=np.int64)
    # счёт отсчётов у соседних уровней (для сравнения "фона")
    cnt_near_min1 = np.zeros(n_ch, dtype=np.int64)
    cnt_near_max1 = np.zeros(n_ch, dtype=np.int64)

    runs = []                              # (ch, first, length, value)
    run_len = np.zeros(n_ch, dtype=np.int64)
    run_first = np.zeros(n_ch, dtype=np.int64)
    run_val = np.zeros(n_ch)

    for start in range(0, n_times, chunk_n):
        stop = min(start + chunk_n, n_times)
        data = raw.get_data(start=start, stop=stop)

        near_hi = np.isclose(data, gmax[:, None], atol=atol[:, None], rtol=0)
        near_lo = np.isclose(data, gmin[:, None], atol=atol[:, None], rtol=0)
        sat_counts += (near_hi | near_lo).sum(axis=1)
        # соседние уровни: на 2–3 LSB внутрь от предела — ожидаемый "фон"
        hi1 = np.isclose(data, gmax[:, None] - 2.5 * lsb[:, None], atol=atol[:, None], rtol=0)
        lo1 = np.isclose(data, gmin[:, None] + 2.5 * lsb[:, None], atol=atol[:, None], rtol=0)
        cnt_near_max1 += hi1.sum(axis=1)
        cnt_near_min1 += lo1.sum(axis=1)




        same = np.diff(data, axis=1, prepend=data[:, :1]) == 0
        for ch in range(n_ch):
            s = same[ch]
            if not s.any():
                if run_len[ch] > 0:
                    runs.append((ch, run_first[ch], run_len[ch], run_val[ch]))
                    run_len[ch] = 0
                continue
            if run_len[ch] > 0 and not s[0]:
                runs.append((ch, run_first[ch], run_len[ch], run_val[ch]))
                run_len[ch] = 0
            d = np.diff(np.r_[0, s.astype(np.int8), 0])
            rs, re = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            n_true = re - rs
            for k in range(len(rs)):
                merged = (k == 0 and run_len[ch] > 0 and s[0])
                L = n_true[k] + (run_len[ch] if merged else 1)
                first = run_first[ch] if merged else start + rs[k] - 1
                val = data[ch, rs[k]]
                if k == len(rs) - 1 and s[-1]:
                    run_len[ch], run_first[ch], run_val[ch] = L, first, val
                else:
                    runs.append((ch, first, L, val))
            if not s[-1]:
                run_len[ch] = 0
    for ch in range(n_ch):
        if run_len[ch] > 0:
            runs.append((ch, run_first[ch], run_len[ch], run_val[ch]))

    # ---------- классификация ----------
    report = {}
    for ch in range(n_ch):
        name = raw.ch_names[ch]
        hi_v, lo_v = gmax[ch], gmin[ch]
        is_clip_val = lambda v, ch=ch: (
            abs(v - gmax[ch]) <= 2 * lsb[ch] or abs(v - gmin[ch]) <= 2 * lsb[ch])

        eps, c_cnt, c_time, f_cnt, f_time = [], 0, 0.0, 0, 0.0
        for (_, first, L, v) in sorted((r for r in runs if r[0] == ch),
                                       key=lambda r: r[1]):
            if L < min_run:
                continue
            t0, t1 = first / sfreq, (first + L) / sfreq
            if is_clip_val(v):
                c_cnt += 1
                c_time += L / sfreq
                eps.append((round(t0, 2), round(t1, 2), float(v),
                            'high' if abs(v - hi_v) < abs(v - lo_v) else 'low'))
            else:
                f_cnt += 1
                f_time += L / sfreq

        sat_frac = sat_counts[ch] / n_times
        # фон: сколько отсчётов у соседнего уровня — при насыщении он в разы меньше
        bg = cnt_near_min1[ch] + cnt_near_max1[ch] + 1
        peak_bg_ratio = sat_counts[ch] / bg

        report[name] = {
            'lsb_V': float(lsb[ch]),
            'gmin_V': float(lo_v), 'gmax_V': float(hi_v),
            'sat_samples': int(sat_counts[ch]),
            'sat_fraction_%': round(100.0 * sat_frac, 4),
            'peak_over_background': round(float(peak_bg_ratio), 2),
            'clip_episodes': c_cnt,
            'clip_time_s': round(c_time, 1),
            'flat_time_s': round(f_time, 1),
            'flag_clip': bool(c_cnt > 0 or sat_frac > frac_threshold
                              and peak_bg_ratio > 3.0),
            'episodes': eps[:20],
        }
    return report



def rms_sliding_window_per_channel(raw, window_sec, step_sec):
    """
    Считает RMS в скользящих окнах для каждого канала отдельно.
    Возвращает:
        rms_matrix: (n_channels, n_windows)
        time_centers_sec: центры окон в секундах (удобнее для heatmap)
    """
    sfreq = raw.info['sfreq']
    data = raw.get_data()  # (n_channels, n_samples)
    n_ch, n_samp = data.shape
    win_samp = int(window_sec * sfreq)

    step_samp = max(1, int(step_sec * sfreq))
    n_windows = int((n_samp - win_samp) / step_samp) + 1
    rms_matrix = np.empty((n_ch, n_windows), dtype=float)

    for i in range(n_windows):
        start = i * step_samp
        end = start + win_samp
        chunk = data[:, start:end]
        # RMS = sqrt(mean(x^2))
        rms_matrix[:, i] = np.sqrt(np.mean(chunk**2, axis=1))
        #Check
        #rms_matrix[:, i] =  np.sqrt(np.sum(chunk**2, axis=1) / chunk.shape[1])

    # Центры окон (для понятной оси времени на heatmap)
    time_centers_sec = (np.arange(n_windows) * step_samp + win_samp / 2) / sfreq

    return rms_matrix, time_centers_sec

def rms_sliding_window_per_channel(raw, window_sec, step_sec, n_avg_windows):
    """
    Считает RMS в скользящих окнах для каждого канала отдельно.

    Параметры
    ---------
    raw : mne.io.Raw
    window_sec : длительность окна RMS, с
    step_sec : шаг скользящего окна, с
    n_avg_windows : сколько окон усреднять в начале/середине/конце

    Возвращает
    ----------
    rms_matrix : (n_channels, n_windows)
    time_centers_sec : центры окон в секундах
    avg_rms : (n_channels, 3) — средний RMS в начале, середине, конце
    """
    sfreq = raw.info['sfreq']
    data = raw.get_data()  # (n_channels, n_samples)
    n_ch, n_samp = data.shape
    win_samp = int(window_sec * sfreq)

    step_samp = max(1, int(step_sec * sfreq))
    n_windows = int((n_samp - win_samp) / step_samp) + 1
    rms_matrix = np.empty((n_ch, n_windows), dtype=float)

    for i in range(n_windows):
        start = i * step_samp
        end = start + win_samp
        chunk = data[:, start:end]
        # RMS = sqrt(mean(x^2))
        rms_matrix[:, i] = np.sqrt(np.mean(chunk**2, axis=1))

    # Центры окон (для оси времени на heatmap)
    time_centers_sec = (np.arange(n_windows) * step_samp + win_samp / 2) / sfreq

    # ---------- средний RMS в начале / середине / конце ----------
    n_avg = min(n_avg_windows, n_windows)          # защита от короткой записи
    mid = n_windows // 2
    # зона середины — центрирована, чтобы не пересекаться с началом и концом
    half = n_avg // 2
    zones = {
        'начало':  np.arange(0, n_avg),
        'середина': np.arange(max(0, mid - half), max(1, mid - half) + n_avg),
        'конец':   np.arange(n_windows - n_avg, n_windows),
    }
    print('zones', zones)
    avg_rms = np.empty((n_ch, 3))
    for j, idx in enumerate(zones.values()):
        avg_rms[:, j] = rms_matrix[:, idx].mean(axis=1)

    # ---------- печать ----------
    zone_names = list(zones.keys())
    print(f"{'Канал':<8}{'Начало (мкВ)':>14}{'Середина (мкВ)':>16}{'Конец (мкВ)':>14}")
    print('-' * 54)
    for ch in range(n_ch):
        name = raw.ch_names[ch]
        b, m, e = avg_rms[ch] * 1e6      # вольты -> микровольты
        print(f"{name:<8}{b:>14.2f}{m:>16.2f}{e:>14.2f}")

    return rms_matrix, time_centers_sec, avg_rms


def make_x_ticks(rms_uv):
    total_time_s = rms_uv.shape[1]
    n_points = 115
    step = total_time_s / (n_points - 1)

    # ось времени от 0 до длительности записи
    time_axis = np.linspace(0, total_time_s, n_points)

    # подписи: круглые значения каждые 10 с, но не дальше конца записи
    t_max = total_time_s
    tick_labels = np.arange(0, np.floor(t_max / 10) * 10 + 1, 10)

    return time_axis, tick_labels

def psd_start_mid_end(raw, bdf_path, seg_sec, fmax, fmin,
                      n_fft, n_overlap, n_cols,
                      save_name='psd_start_mid_end.png'):
    """
    Строит Welch-PSD для каждого канала по трём сегментам записи:
    начало, середина, конец. Каждый канал — отдельный субплот
    с тремя кривыми (начало/середина/конец).

    Параметры
    ---------
    raw : mne.io.Raw
    seg_sec : длительность каждого сегмента, с (по умолчанию 30 мин)
    fmin, fmax : диапазон частот PSD, Гц
    n_fft : длина окна Уэлча, отсчётов (2500 = 10 с при 250 Гц)
    n_overlap : перекрытие окон (0 — экономно для длинных сегментов)
    n_cols : колонок в сетке субплотов
    save_name : имя файла для сохранения

    Возвращает
    ----------
    fig : фигура matplotlib
    psd_results : dict {'start': (n_ch, n_freqs), 'mid': ..., 'end': ...}
                  в дБ, плюс freqs и чаны — для дальнейшего анализа
    """
    sfreq = float(raw.info['sfreq'])
    n_times = raw.n_times
    seg_samp = int(seg_sec * sfreq)

    # ---------- границы трёх сегментов ----------
    # начало — от 0; конец — последние seg_sec; середина — центрирована
    seg_bounds = {
        'start': (0, seg_samp),
        'mid':   (max(0, (n_times - seg_samp) // 2),
                  max(0, (n_times - seg_samp) // 2) + seg_samp),
        'end':   (n_times - seg_samp, n_times),
    }

    colors = {'start': 'tab:blue', 'mid': 'tab:green', 'end': 'tab:red'}
    labels = {'start': f'начало (0–{seg_sec//60} мин)',
              'mid':   'середина',
              'end':   f'конец (−{seg_sec//60} мин)'}

    # ---------- расчёт PSD по сегментам ----------
    psd_results = {}
    freqs = None
    ch_names = raw.ch_names
    for key, (s0, s1) in seg_bounds.items():
        seg = raw.copy().crop(tmin=s0 / sfreq, tmax=(s1 - 1) / sfreq)
        psd = seg.compute_psd(
            method='welch',
            fmin=fmin, fmax=fmax,
            n_fft=n_fft,
            n_overlap=n_overlap,
            average='median',
            n_jobs=-1,
            verbose=False,
        )
        if freqs is None:
            freqs = psd.freqs
        psd_results[key] = 10 * np.log10(psd.get_data())  # (n_ch, n_freqs), дБ
        del seg  # сегмент больше не нужен — память экономим


    n_ch = len(ch_names)
    n_rows = int(np.ceil(n_ch / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3, n_rows * 2.4),
                             sharex=True, sharey=True)

    for i, ax in enumerate(axes.flat):
        if i < n_ch:
            for key in ('start', 'mid', 'end'):
                ax.plot(freqs, psd_results[key][i],
                        lw=0.8, color=colors[key], label=labels[key])
            ax.set_title(ch_names[i], fontsize=8)
            ax.tick_params(labelsize=6)
            ax.grid(True, which='both', alpha=0.3)
            ax.set_xlim(fmin, fmax)
            for f in (4, 8, 13):                      # границы ритмов θ, α, β
                ax.axvline(f, color='0.85', lw=0.5, ls='--', zorder=0)
        else:
            ax.set_visible(False)

    for ax in axes[-1, :n_cols]:
        ax.set_xlabel('Частота, Гц', fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel('Мощность, дБ', fontsize=7)

    # общая легенда сверху
    handles = [plt.Line2D([0], [0], color=colors[k], lw=1.5) for k in colors]
    fig.legend(handles, [labels[k] for k in colors],
               loc='upper center', ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(f'{bdf_path.stem} PSD (Welch): начало / середина / конец записи',
                 fontsize=11, y=1.02)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fname = os.path.join(base_dir, save_name)
    fig.savefig(fname, dpi=300, bbox_inches='tight')

    return fig, {'freqs': freqs,
                 'ch_names': ch_names,
                 'psd_db': psd_results}

# 1. Пути и загрузка сырых данных

#base_dir = Path(r'C:\Users\msasha\Desktop\Battery\NeoRec21\AUSDX64GUICL10A1-RA1\9751')
#bdf_path = base_dir / 'test_1.bdf'
#base_dir = Path(r'C:\Users\msasha\Desktop\Battery\NeoRec21\AUSDX64GUICL10A1-RA1\9741')
#bdf_path = base_dir / 'test_2.bdf'
#base_dir = Path(r'C:\Users\msasha\Desktop\Battery\NeoRec21\AUSDX64GUICL10A1-RA1\9743')
#bdf_path = base_dir / 'test_3.bdf'
base_dir = Path(r'C:\Users\msasha\Desktop\Battery\NeoRec21\AUSDX64GUICL10A1-RA1\9746')
bdf_path = base_dir / 'test_4.bdf'
raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose=True)



#TODO - Check the integrity of data

# 2. Проверка артефактов на СЫРОМ сигнале (до фильтрации!)
clip_report = detect_clipping_empirical(raw, min_run_sec=0.5)
print("\n--- Отчёт по клиппингу ---")
for ch, r in clip_report.items():
    status = 'КЛИППИНГ' if r['flag_clip'] else 'ок'
    print(f"{ch:<12} {status:<10} доля на пределе: {r['sat_fraction_%']:>8}% "
          f"пик/фон: {r['peak_over_background']:>7} "
          f"эпизодов: {r['clip_episodes']:>4}, плато: {r['clip_time_s']} с, "
          f"плоских (не на пределе): {r['flat_time_s']} с")
    for t0, t1, v, side in r['episodes'][:5]:
        print(f"    {t0:>10.1f} – {t1:>10.1f} с, уровень {v:.3e} В ({side})")

flat_report = detect_flat(raw, flat_min_sec=1.0, clip_min_sec=0.5)
print("\n--- Отчёт по плоским участкам ---")
print(f"{'Канал':<15}{'Плоское, с':>12}{'Макс.плоск., с':>16}{'Клип.эпиз.':>12}{'Клип., с':>10}  Статус")
for name, r in flat_report.items():
    status = 'ПЛОСКИЙ' if r['flag_flat'] else ('ПРОБЛЕМА' if r['flag_problem'] else 'ок')
    print(f"{name:<15}{r['flat_time_s']:>12}{r['longest_flat_s']:>16}"
          f"{r['clip_episodes']:>12}{r['clip_time_s']:>10}  {status}")

# 3. Полосовая фильтрация копии для расчёта RMS и спектров
raw_filt = raw.copy().filter(0.5, 35.0, verbose=False)

# 4. Спектральный анализ (начало / середина / конец)
fig_psd, res = psd_start_mid_end(
    raw_filt,
    bdf_path,
    seg_sec=60,
    fmin=0.5,
    fmax=35.0,
    n_fft=1000,       # окно 4 с (шаг 0.25 Гц) при sfreq = 250 Гц
    n_overlap=500,    # 50% перекрытия
    n_cols=5,
    save_name=str(base_dir / 'psd_start_mid_end.png')
)
delta_db = res['psd_db']['end'] - res['psd_db']['start']

# 5. Расчёт RMS в 1-минутном окне (один вызов с корректной распаковкой 3 значений)
rms_mat, t_centers, avg_rms = rms_sliding_window_per_channel(
    raw_filt, window_sec=60.0, step_sec=60.0, n_avg_windows=5
)

# 6. Построение и сохранение тепловой карты шума (RMS heatmap)
rms_uv = rms_mat * 1e6
time_axis, tick_labels = make_x_ticks(rms_uv)

fig_hm, ax = plt.subplots(figsize=(30, 10))
vmax_auto = float(np.percentile(rms_uv, 95))
sns.heatmap(
    rms_uv,
    cmap='viridis',
    cbar_kws={'label': 'RMS (µV)'},
    yticklabels=raw_filt.ch_names,
    vmin=0,
    vmax=120 ,
    ax=ax
)
title = f'{bdf_path.stem}: Карта шума (RMS, 1 min sliding window)'
ax.set_title(title, fontsize=18, pad=12)
ax.set_xticks(tick_labels.astype(int))
ax.set_xticklabels([f'{t:.0f}' for t in tick_labels], fontsize=18, rotation=90)
ax.tick_params(axis='y', labelsize=18)
ax.tick_params(axis='x', pad=5)

ax.set_xlabel('Время, мин', fontsize=18, labelpad=8)
ax.set_ylabel('Канал', fontsize=18, labelpad=8)

# Если используете sns.heatmap, можно также увеличить шрифт подписи и делений colorbar:
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=12)
cbar.set_label('RMS (µV)', fontsize=14)

plt.tight_layout()
heatmap_path = base_dir / 'rms_heatmap.png'
print('Saving in {}'.format(heatmap_path))
fig_hm.savefig(heatmap_path, dpi=300, bbox_inches='tight')
plt.show()

