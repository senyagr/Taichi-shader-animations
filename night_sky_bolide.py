import numpy as np
import taichi as ti
import taichi.math as tm

try:
    from gui import BaseShader
except ImportError:
    class BaseShader:
        """Базовый класс шейдера с полем пикселей и выводом в окно."""

        def __init__(self, width: int = 960, height: int = 540, title: str = "Night Sky & Bolide"):
            """Задает размер окна, заголовок и поле RGB пикселей."""
            self.width = width
            self.height = height
            self.title = title
            self.pixels = ti.Vector.field(3, dtype=ti.f32, shape=(width, height))

        @ti.func
        def main_image(self, uv: tm.vec2, t: ti.f32) -> tm.vec3:
            """Считает цвет точки uv в момент времени t."""
            return tm.vec3(0.0, 0.0, 0.0)

        @ti.kernel
        def render_frame(self, t: ti.f32):
            """Рендерит кадр целиком в поле пикселей для времени t."""
            aspect = ti.cast(self.width, ti.f32) / ti.cast(self.height, ti.f32)
            for i, j in self.pixels:
                nx = (ti.cast(i, ti.f32) + 0.5) / ti.cast(self.width, ti.f32)
                ny = (ti.cast(j, ti.f32) + 0.5) / ti.cast(self.height, ti.f32)
                uv = tm.vec2((nx * 2.0 - 1.0) * aspect, ny * 2.0 - 1.0)
                col = self.main_image(uv, t)
                self.pixels[i, j] = tm.clamp(col, 0.0, 1.0)

        def run_window(self, dt: float = 0.016):
            """Открывает окно Taichi и крутит анимацию в цикле."""
            gui = ti.GUI(self.title, res=(self.width, self.height))
            step = 0
            while gui.running:
                self.render_frame(step * dt)
                gui.set_image(self.pixels.to_numpy())
                gui.show()
                step += 1


ti.init(arch=ti.gpu, default_fp=ti.f32)


@ti.data_oriented
class NightSkyBolideShader(BaseShader):
    """Анимация звездопада, летящего болида, сияния и гор на ночном небе."""

    def __init__(self, width: int = 960, height: int = 540):
        """Создает экземпляр шейдера с нужным разрешением."""
        super().__init__(width=width, height=height, title="Night Sky: Bolide & Meteor Shower")

    @ti.func
    def hash21(self, p: tm.vec2) -> ti.f32:
        """Возвращает псевдослучайное число от 0 до 1 по вектору p."""
        p3 = tm.fract(tm.vec3(p.x, p.y, p.x) * 0.1031)
        p3 += tm.dot(p3, tm.vec3(p3.y, p3.z, p3.x) + 33.33)
        return tm.fract((p3.x + p3.y) * p3.z)

    @ti.func
    def hash22(self, p: tm.vec2) -> tm.vec2:
        """Возвращает пару псевдослучайных чисел по координате p."""
        return tm.vec2(self.hash21(p), self.hash21(p + tm.vec2(37.7, 11.3)))

    @ti.func
    def value_noise(self, p: tm.vec2) -> ti.f32:
        """Считает гладкий двумерный шум в клетке."""
        i = tm.floor(p)
        f = tm.fract(p)
        u = f * f * (3.0 - 2.0 * f)
        a = self.hash21(i)
        b = self.hash21(i + tm.vec2(1.0, 0.0))
        c = self.hash21(i + tm.vec2(0.0, 1.0))
        d = self.hash21(i + tm.vec2(1.0, 1.0))
        return tm.mix(tm.mix(a, b, u.x), tm.mix(c, d, u.x), u.y)

    @ti.func
    def fbm_cloud(self, p: tm.vec2) -> tm.f32:
        """Складывает три октавы шума для дымки и Млечного Пути."""
        val = 0.0
        amp = 0.5
        q = p
        for _ in range(3):
            val += amp * self.value_noise(q)
            q = q * 2.05 + tm.vec2(13.1, 7.4)
            amp *= 0.5
        return val

    @ti.func
    def rot2d(self, p: tm.vec2, angle: ti.f32) -> tm.vec2:
        """Поворачивает точку p на угол angle."""
        c = tm.cos(angle)
        s = tm.sin(angle)
        return tm.mat2([[c, -s], [s, c]]) @ p

    @ti.func
    def sdf_circle(self, p: tm.vec2, r: ti.f32) -> ti.f32:
        """SDF круга радиуса r."""
        return tm.length(p) - r

    @ti.func
    def sdf_segment(self, p: tm.vec2, a: tm.vec2, b: tm.vec2) -> ti.f32:
        """SDF отрезка от точки a до точки b."""
        pa = p - a
        ba = b - a
        h = tm.clamp(tm.dot(pa, ba) / tm.dot(ba, ba), 0.0, 1.0)
        return tm.length(pa - ba * h)

    @ti.func
    def sdf_ring(self, p: tm.vec2, r: ti.f32, thick: ti.f32) -> ti.f32:
        """SDF кольца радиуса r и полутолщины thick."""
        return abs(tm.length(p) - r) - thick

    @ti.func
    def sdf_cross_flare(self, p: tm.vec2, arm_len: ti.f32, arm_thick: ti.f32) -> ti.f32:
        """SDF крестового блика вокруг яркой звезды."""
        d_h = self.sdf_segment(p, tm.vec2(-arm_len, 0.0), tm.vec2(arm_len, 0.0)) - arm_thick
        d_v = self.sdf_segment(p, tm.vec2(0.0, -arm_len), tm.vec2(0.0, arm_len)) - arm_thick
        return tm.min(d_h, d_v)

    @ti.func
    def smooth_min(self, a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
        """Плавный минимум двух расстояний с радиусом скругления k."""
        h = tm.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
        return tm.mix(b, a, h) - k * h * (1.0 - h)

    @ti.func
    def bolide_pos(self, t: ti.f32) -> tm.vec2:
        """Координаты главного болида по дуге в момент t."""
        # [Элемент №1 | Вид 2: функция вида f(x, t)] Дуга полета болида во времени.
        u = tm.fract(t * 0.13)
        x = tm.mix(-1.35, 1.25, u)
        y = 0.66 - 0.96 * u + 0.14 * tm.sin(u * 3.14159265)
        return tm.vec2(x, y)

    @ti.func
    def far_ridge_height(self, x: ti.f32) -> ti.f32:
        """Высота дальнего хребта в точке x."""
        # [Элемент №2 | Вид 2: функция вида f(x)] Профиль дальнего хребта по x.
        return -0.44 + 0.14 * tm.sin(x * 1.4 + 0.8) + 0.06 * tm.cos(x * 3.3 - 0.4)

    @ti.func
    def near_ridge_height(self, x: ti.f32) -> ti.f32:
        """Высота ближнего хребта в точке x."""
        # [Элемент №3 | Вид 2: функция вида f(x)] Профиль ближнего хребта по x.
        return -0.64 + 0.11 * tm.cos(x * 2.2 - 1.1) + 0.04 * tm.sin(x * 5.7 + 0.6)

    @ti.func
    def aurora_band(self, uv: tm.vec2, t: ti.f32) -> tm.vec2:
        """Яркость северного сияния и параметр смешивания его оттенков."""
        # [Элемент №4 | Вид 2: функция вида f(x, t)] Волны северного сияния над горизонтом.
        axis_y = 0.14 + 0.11 * tm.sin(uv.x * 2.1 + t * 0.75) + 0.05 * tm.cos(uv.x * 4.6 - t * 1.1)
        band = tm.exp(-tm.pow((uv.y - axis_y) * 7.5, 2.0))
        curtains = 0.65 + 0.35 * tm.sin(uv.x * 11.0 + t * 2.4 + uv.y * 6.0)
        vis = tm.smoothstep(-0.48, 0.25, uv.y)
        intensity = band * curtains * vis * 0.72
        mix_fac = tm.clamp(0.5 + 0.5 * tm.sin(uv.x * 2.5 + t * 0.9), 0.0, 1.0)
        return tm.vec2(intensity, mix_fac)

    @ti.func
    def main_image(self, uv: tm.vec2, t: ti.f32) -> tm.vec3:
        """Собирает итоговый цвет кадра для координаты uv и времени t."""
        # [Элемент №5 | Вид 6: смешивание цветов] Градиент неба от индиго и фиолетового к темно-синему зениту.
        sky_t = tm.clamp((uv.y + 0.65) / 1.65, 0.0, 1.0)
        horizon_col = tm.vec3(0.05, 0.07, 0.20)
        mid_sky_col = tm.vec3(0.14, 0.05, 0.24)
        zenith_col = tm.vec3(0.012, 0.015, 0.06)
        sky_low_mid = tm.mix(horizon_col, mid_sky_col, tm.smoothstep(0.0, 0.55, sky_t))
        col = tm.mix(sky_low_mid, zenith_col, tm.smoothstep(0.45, 1.0, sky_t))

        # Дымка и полоса Млечного Пути
        band_coord = self.rot2d(uv, 0.42)
        milky_mask = tm.exp(-tm.pow(band_coord.y * 2.2, 2.0))
        nebula = self.fbm_cloud(uv * 2.8 + tm.vec2(t * 0.015, -t * 0.01))
        col += tm.vec3(0.11, 0.12, 0.30) * nebula * milky_mask * 0.85

        # [Элемент №6 | Вид 6: смешивание цветов] Бирюзовые и фиолетовые переливы северного сияния.
        aur_data = self.aurora_band(uv, t)
        aur_col = tm.mix(tm.vec3(0.08, 0.86, 0.72), tm.vec3(0.48, 0.22, 0.90), aur_data.y)
        col = tm.mix(col, col + aur_col * 0.58, tm.clamp(aur_data.x, 0.0, 1.0))

        b_pos = self.bolide_pos(t)
        b_next = self.bolide_pos(t + 0.02)
        vel = tm.normalize(b_next - b_pos)

        # [Элемент №7 | Вид 4: нелинейное преобразование пространства] Искажение пространства вокруг болида.
        to_b = uv - b_pos
        d_b = tm.length(to_b)
        lens = 0.038 * tm.exp(-d_b * 3.8) / (d_b + 0.14)
        uv_sky = uv - tm.normalize(to_b + tm.vec2(1e-5, 1e-5)) * lens

        # [Элемент №8 | Вид 4: нелинейное преобразование пространства] Разбиение на ячейки через fract для звезд.
        grid_uv = uv_sky * 21.0
        cell = tm.floor(grid_uv)
        local = tm.fract(grid_uv) - 0.5
        rnd = self.hash22(cell)

        # [Элемент №9 | Вид 2: функция вида f(x, t)] Мерцание звезд с разной частотой и фазой.
        freq = 3.2 + rnd.y * 5.5
        phase_s = t * freq + rnd.x * 6.2831853
        twinkle = tm.clamp(0.20 + 0.80 * tm.pow(0.5 + 0.5 * tm.sin(phase_s), 1.4), 0.15, 1.25)

        if rnd.x > 0.82:
            star_p = local - (rnd - 0.5) * 0.55
            r_dot = tm.length(star_p)
            # [Элемент №10 | Вид 5: сглаживающая функция] Мягкий ореол звезд через smoothstep.
            dot_glow = (1.0 - tm.smoothstep(0.0, 0.095, r_dot)) * (0.35 + 0.75 * rnd.y)
            star_tint = tm.mix(tm.vec3(0.68, 0.85, 1.0), tm.vec3(1.0, 0.88, 0.58), rnd.y)
            col += star_tint * dot_glow * twinkle * 1.15

            if rnd.y > 0.78:
                # [Элемент №11 | Вид 1: SDF] Крестовый блик у ярких звезд.
                d_flare = self.sdf_cross_flare(star_p, 0.17, 0.006)
                flare_glow = 1.0 - tm.smoothstep(0.0, 0.04, d_flare)
                col += star_tint * flare_glow * twinkle * 0.65

        # [Элемент №12 | Вид 4: нелинейное преобразование пространства] Повтор ячеек через fract для частиц пыли.
        dust_uv = uv * 9.5 + tm.vec2(-t * 0.25, t * 0.12)
        dust_cell = tm.floor(dust_uv)
        dust_local = tm.fract(dust_uv) - 0.5
        dust_rnd = self.hash22(dust_cell)
        if dust_rnd.x > 0.88:
            d_spark = self.sdf_circle(dust_local - (dust_rnd - 0.5) * 0.5, 0.032)
            # [Элемент №13 | Вид 5: сглаживающая функция] Плавное свечение пылинок через smoothstep.
            dust_glow = (1.0 - tm.smoothstep(0.0, 0.08, d_spark)) * (0.5 + 0.5 * tm.sin(t * 5.0 + dust_rnd.y * 6.28))
            col += tm.vec3(0.75, 0.88, 1.0) * dust_glow * 0.35

        # Звездопад: 4 метеора по диагонали
        for m_i in range(4):
            fm = ti.cast(m_i, ti.f32)
            # [Элемент №14 | Вид 4: нелинейное преобразование пространства] Зацикливание фазы полета метеора по t.
            m_phase = tm.fract(t * (0.36 + fm * 0.10) + fm * 0.27)

            # [Элемент №15 | Вид 3: линейное преобразование пространства] Поворот направления полета метеора.
            m_angle = -0.54 - fm * 0.10
            m_dir = self.rot2d(tm.vec2(1.0, 0.0), m_angle)
            m_start = tm.vec2(-0.95 + fm * 0.55, 0.90 - fm * 0.08)
            m_head = m_start + m_dir * (m_phase * 1.48)

            env = tm.sin(m_phase * 3.14159265)
            m_tail = m_head - m_dir * (0.16 + 0.04 * fm) * env

            # [Элемент №16 | Вид 1: SDF] След метеора как отрезок.
            d_m = self.sdf_segment(uv_sky, m_tail, m_head)
            # [Элемент №17 | Вид 5: сглаживающая функция] Затухание хвоста метеора через smoothstep.
            m_glow = (1.0 - tm.smoothstep(0.0, 0.017, d_m)) * env
            m_col = tm.mix(tm.vec3(0.18, 0.82, 0.94), tm.vec3(1.0, 0.85, 0.45), m_glow)
            col += m_col * m_glow * 1.2

        # [Элемент №18 | Вид 3: линейное преобразование пространства] Сдвиг координат к центру болида.
        p_b = uv - b_pos

        # [Элемент №19 | Вид 3: линейное преобразование пространства] Пульсация масштаба плазменного ядра.
        pulse = 1.0 + 0.14 * tm.sin(t * 13.0)
        # [Элемент №20 | Вид 1: SDF] Ядро болида через SDF круга.
        d_core = self.sdf_circle(p_b / pulse, 0.040) * pulse

        # [Элемент №21 | Вид 2: функция вида f(x, t)] Волновой изгиб вдоль хвоста болида.
        proj_back = -tm.dot(p_b, vel)
        perp_dir = tm.vec2(-vel.y, vel.x)
        turb = 0.032 * tm.sin(proj_back * 26.0 - t * 22.0) * tm.clamp(proj_back * 2.4, 0.0, 1.0)
        p_tail = p_b + perp_dir * turb

        d_tail_main = self.sdf_segment(p_tail, tm.vec2(0.0, 0.0), -vel * 0.62)
        spread = 0.08 * tm.clamp(proj_back * 2.2, 0.0, 1.0) + 0.02 * tm.sin(proj_back * 18.0 - t * 16.0)
        d_branch_up = self.sdf_segment(
            p_b + perp_dir * (turb * 0.7 - spread),
            tm.vec2(0.0, 0.0),
            -vel * 0.48 + perp_dir * 0.09,
        )
        d_branch_dn = self.sdf_segment(
            p_b + perp_dir * (turb * 0.7 + spread),
            tm.vec2(0.0, 0.0),
            -vel * 0.48 - perp_dir * 0.09,
        )
        d_branches = tm.min(d_branch_up, d_branch_dn)

        # [Элемент №22 | Вид 5: сглаживающая функция] Плавное слияние ядра и нитей хвоста через smooth_min.
        d_bolide = self.smooth_min(d_core, d_tail_main - 0.009, 0.042)
        d_plume = self.smooth_min(d_bolide, d_branches - 0.004, 0.035)

        # [Элемент №23 | Вид 1: SDF] Ударная волна впереди болида через SDF кольца.
        d_wave = self.sdf_ring(p_b - vel * 0.028, 0.095 + 0.014 * tm.sin(t * 16.0), 0.0025)
        front_mask = tm.smoothstep(-0.02, 0.06, tm.dot(tm.normalize(p_b + tm.vec2(1e-5, 1e-5)), vel))
        wave_glow = (1.0 - tm.smoothstep(0.0, 0.026, abs(d_wave))) * (0.35 + 0.65 * front_mask)

        # [Элемент №24 | Вид 3: линейное преобразование пространства] Вращение кольца искр вокруг болида.
        p_sparks = self.rot2d(p_b, t * 3.2)
        d_sparks = self.sdf_ring(p_sparks, 0.074, 0.0035)
        sparks_glow = (1.0 - tm.smoothstep(0.0, 0.028, abs(d_sparks))) * 0.48

        spark_trail_glow = 0.0
        for s_i in range(4):
            fs = ti.cast(s_i, ti.f32)
            s_dist = 0.10 + fs * 0.11 + 0.03 * tm.sin(t * 9.0 + fs * 2.1)
            s_lat = 0.035 * tm.sin(t * 11.0 + fs * 1.7) * (1.0 if s_i % 2 == 0 else -1.0)
            s_center = -vel * s_dist + perp_dir * s_lat
            d_sp = self.sdf_circle(p_b - s_center, 0.008)
            spark_trail_glow += (1.0 - tm.smoothstep(0.0, 0.024, d_sp)) * 0.55

        # [Элемент №25 | Вид 6: смешивание цветов] Переход цвета болида от золота и оранжевого к бирюзовому шлейфу.
        b_glow = 1.0 - tm.smoothstep(-0.006, 0.12, d_plume)
        tail_ratio = tm.clamp(proj_back / 0.62, 0.0, 1.0)
        gold_to_orange = tm.mix(tm.vec3(1.0, 0.84, 0.30), tm.vec3(1.0, 0.42, 0.08), tm.clamp(tail_ratio * 1.7, 0.0, 1.0))
        shroud_col = tm.mix(gold_to_orange, tm.vec3(0.14, 0.85, 0.95), tm.smoothstep(0.32, 1.0, tail_ratio))
        bolide_final = tm.mix(shroud_col, tm.vec3(1.0, 0.95, 0.75), tm.pow(b_glow, 2.1))

        col += bolide_final * b_glow * 1.55
        col += tm.vec3(0.22, 0.86, 0.96) * wave_glow
        col += tm.vec3(1.0, 0.78, 0.25) * sparks_glow
        col += tm.vec3(1.0, 0.65, 0.18) * spark_trail_glow

        # [Элемент №26 | Вид 1: SDF] Полуплоскость дальнего горного хребта.
        d_far = uv.y - self.far_ridge_height(uv.x)
        # [Элемент №27 | Вид 5: сглаживающая функция] Подсветка гребня дальних гор через smoothstep.
        far_rim = 1.0 - tm.smoothstep(0.0, 0.06, abs(d_far))
        far_mask = 1.0 - tm.smoothstep(-0.004, 0.004, d_far)
        far_col = tm.vec3(0.03, 0.035, 0.13) + tm.vec3(0.12, 0.62, 0.64) * far_rim
        col = tm.mix(col, far_col, far_mask)

        d_near = uv.y - self.near_ridge_height(uv.x)
        near_mask = 1.0 - tm.smoothstep(-0.004, 0.004, d_near)
        flash = tm.exp(-tm.length(uv - b_pos) * 1.5) * 0.45
        # [Элемент №28 | Вид 6: смешивание цветов] Отблеск болида на ближнем хребте.
        warm_flash = tm.mix(tm.vec3(1.0, 0.44, 0.08), tm.vec3(1.0, 0.84, 0.32), flash)
        near_col = tm.vec3(0.015, 0.015, 0.05) + warm_flash * flash
        col = tm.mix(col, near_col, near_mask)

        return col


def export_video(filename: str = "night_sky_bolide.mp4", duration_sec: float = 8.0, fps: int = 30) -> str:
    """Сохраняет анимацию в MP4 (или в GIF, если не подхватился кодек)."""
    shader = NightSkyBolideShader(width=960, height=540)
    total_frames = int(duration_sec * fps)
    frames = []
    for frame_idx in range(total_frames):
        t = frame_idx / fps
        shader.render_frame(t)
        img = shader.pixels.to_numpy()
        img = np.transpose(img, (1, 0, 2))
        img = np.flipud(img)
        frames.append(np.clip(img * 255.0, 0, 255).astype(np.uint8))

    try:
        import imageio.v2 as imageio
        writer = imageio.get_writer(filename, fps=fps, codec="libx264", quality=8)
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        return filename
    except Exception:
        from PIL import Image
        gif_name = filename.rsplit(".", 1)[0] + ".gif"
        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(
            gif_name,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000 / fps),
            loop=0,
        )
        return gif_name


if __name__ == "__main__":
    shader = NightSkyBolideShader(width=960, height=540)
    shader.run_window(dt=0.016)