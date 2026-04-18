import taichi as ti

# 初始化 Taichi
ti.init(arch=ti.gpu)

# 窗口分辨率
res_x, res_y = 800, 600
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(res_x, res_y))

# 定义全局交互参数
Ka = ti.field(ti.f32, shape=())
Kd = ti.field(ti.f32, shape=())
Ks = ti.field(ti.f32, shape=())
shininess = ti.field(ti.f32, shape=())
use_blinn_phong = ti.field(ti.i32, shape=())
use_shadow = ti.field(ti.i32, shape=())

# ==================== 场景常量 ====================
# 球体
sphere_center = ti.Vector([-1.2, -0.2, 0.0])
sphere_radius = 1.2

# 圆锥
cone_apex = ti.Vector([1.2, 1.2, 0.0])
cone_base_y = -1.4
cone_radius = 1.2

# 地面（用于展示阴影效果）
ground_y = -1.4

# 光源
light_pos_val = ti.Vector([2.0, 3.0, 4.0])
light_color_val = ti.Vector([1.0, 1.0, 1.0])

# 摄像机
cam_pos_val = ti.Vector([0.0, 0.0, 5.0])


@ti.func
def normalize(v):
    return v / v.norm(1e-5)


@ti.func
def reflect(I, N):
    return I - 2.0 * I.dot(N) * N


# ==================== 几何体相交测试 ====================

@ti.func
def intersect_sphere(ro, rd, center, radius):
    """测试光线与球体相交"""
    t = -1.0
    normal = ti.Vector([0.0, 0.0, 0.0])
    oc = ro - center
    b = 2.0 * oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    delta = b * b - 4.0 * c
    if delta > 0:
        t1 = (-b - ti.sqrt(delta)) / 2.0
        if t1 > 0.001:
            t = t1
            p = ro + rd * t
            normal = normalize(p - center)
        else:
            t2 = (-b + ti.sqrt(delta)) / 2.0
            if t2 > 0.001:
                t = t2
                p = ro + rd * t
                normal = normalize(p - center)
    return t, normal


@ti.func
def intersect_cone(ro, rd, apex, base_y, radius):
    """测试光线与竖直圆锥相交"""
    t = -1.0
    normal = ti.Vector([0.0, 0.0, 0.0])
    H = apex.y - base_y
    k = (radius / H) ** 2

    ro_local = ro - apex

    A = rd.x**2 + rd.z**2 - k * rd.y**2
    B = 2.0 * (ro_local.x * rd.x + ro_local.z * rd.z - k * ro_local.y * rd.y)
    C = ro_local.x**2 + ro_local.z**2 - k * ro_local.y**2

    if ti.abs(A) > 1e-5:
        delta = B**2 - 4.0 * A * C
        if delta > 0:
            t1 = (-B - ti.sqrt(delta)) / (2.0 * A)
            t2 = (-B + ti.sqrt(delta)) / (2.0 * A)

            t_first = t1
            t_second = t2
            if t1 > t2:
                t_first, t_second = t_second, t_first

            y1 = ro_local.y + t_first * rd.y
            if t_first > 0.001 and -H <= y1 <= 0:
                t = t_first
            else:
                y2 = ro_local.y + t_second * rd.y
                if t_second > 0.001 and -H <= y2 <= 0:
                    t = t_second

            if t > 0:
                p_local = ro_local + rd * t
                normal = normalize(ti.Vector([p_local.x, -k * p_local.y, p_local.z]))

    # 底面圆盘求交
    if ti.abs(rd.y) > 1e-6:
        t_cap = (base_y - ro.y) / rd.y
        if t_cap > 0.001:
            hit_x = ro.x + t_cap * rd.x - apex.x
            hit_z = ro.z + t_cap * rd.z - apex.z
            if hit_x * hit_x + hit_z * hit_z <= radius * radius:
                if t < 0.0 or t_cap < t:
                    t = t_cap
                    normal = ti.Vector([0.0, -1.0, 0.0])

    return t, normal


@ti.func
def intersect_ground(ro, rd):
    """测试光线与地面平面相交"""
    t = -1.0
    normal = ti.Vector([0.0, 1.0, 0.0])
    if ti.abs(rd.y) > 1e-6:
        t_hit = (ground_y - ro.y) / rd.y
        if t_hit > 0.001:
            hit_x = ro.x + t_hit * rd.x
            hit_z = ro.z + t_hit * rd.z
            if -6.0 < hit_x < 6.0 and -6.0 < hit_z < 6.0:
                t = t_hit
    return t, normal


# ==================== 阴影射线检测（选做2） ====================

@ti.func
def is_in_shadow(p):
    """从交点向光源发射阴影射线，检测是否被其他物体遮挡"""
    to_light = light_pos_val - p
    light_dist = to_light.norm()
    shadow_dir = normalize(to_light)
    shadow_origin = p + shadow_dir * 0.02  # 偏移避免自交

    blocked = False

    # 检查是否被球体遮挡
    t_s, _ = intersect_sphere(shadow_origin, shadow_dir, sphere_center, sphere_radius)
    if 0.0 < t_s < light_dist:
        blocked = True

    # 检查是否被圆锥遮挡
    if not blocked:
        t_c, _ = intersect_cone(shadow_origin, shadow_dir, cone_apex, cone_base_y, cone_radius)
        if 0.0 < t_c < light_dist:
            blocked = True

    return blocked


# ==================== 主渲染 Kernel ====================

@ti.kernel
def render():
    for i, j in pixels:
        u = (i - res_x / 2.0) / res_y * 2.0
        v = (j - res_y / 2.0) / res_y * 2.0

        ro = cam_pos_val
        rd = normalize(ti.Vector([u, v, -1.0]))

        # 深度测试：记录最近交点
        min_t = 1e10
        hit_normal = ti.Vector([0.0, 0.0, 0.0])
        hit_color = ti.Vector([0.0, 0.0, 0.0])

        # 1. 红色球体（左侧）
        t_sph, n_sph = intersect_sphere(ro, rd, sphere_center, sphere_radius)
        if 0 < t_sph < min_t:
            min_t = t_sph
            hit_normal = n_sph
            hit_color = ti.Vector([0.8, 0.1, 0.1])

        # 2. 紫色圆锥（右侧）
        t_cone, n_cone = intersect_cone(ro, rd, cone_apex, cone_base_y, cone_radius)
        if 0 < t_cone < min_t:
            min_t = t_cone
            hit_normal = n_cone
            hit_color = ti.Vector([0.6, 0.2, 0.8])

        # 3. 灰色地面（用于展示阴影）
        t_gnd, n_gnd = intersect_ground(ro, rd)
        if 0 < t_gnd < min_t:
            min_t = t_gnd
            hit_normal = n_gnd
            hit_color = ti.Vector([0.4, 0.4, 0.45])

        # 背景色
        color = ti.Vector([0.05, 0.15, 0.15])

        # 如果击中了任何物体
        if min_t < 1e9:
            p = ro + rd * min_t
            N = hit_normal

            L = normalize(light_pos_val - p)
            V = normalize(ro - p)

            # --- 选做2：硬阴影检测 ---
            in_shadow = False
            if use_shadow[None] == 1:
                in_shadow = is_in_shadow(p)

            if in_shadow:
                # 阴影中：只有环境光
                color = Ka[None] * light_color_val * hit_color
            else:
                # --- 环境光 ---
                ambient = Ka[None] * light_color_val * hit_color

                # --- 漫反射 ---
                diff = ti.max(0.0, N.dot(L))
                diffuse = Kd[None] * diff * light_color_val * hit_color

                # --- 镜面高光 ---
                spec = 0.0
                if use_blinn_phong[None] == 1:
                    # 选做1：Blinn-Phong，使用半程向量 H
                    H = normalize(L + V)
                    spec = ti.max(0.0, N.dot(H)) ** shininess[None]
                else:
                    # 标准 Phong，使用反射向量 R
                    R = normalize(reflect(-L, N))
                    spec = ti.max(0.0, R.dot(V)) ** shininess[None]

                specular = Ks[None] * spec * light_color_val

                color = ambient + diffuse + specular

        pixels[i, j] = ti.math.clamp(color, 0.0, 1.0)


def main():
    window = ti.ui.Window("Phong Shading Demo", (res_x, res_y))
    canvas = window.get_canvas()
    gui = window.get_gui()

    # 初始化材质参数
    Ka[None] = 0.2
    Kd[None] = 0.7
    Ks[None] = 0.5
    shininess[None] = 32.0
    use_blinn_phong[None] = 0
    use_shadow[None] = 0

    # 用于 checkbox 的 Python 布尔值
    blinn_phong_on = False
    shadow_on = False

    while window.running:
        # 执行并行渲染
        render()

        # 将渲染结果绘制到画布
        canvas.set_image(pixels)

        # 绘制交互面板
        with gui.sub_window("Material Parameters", 0.7, 0.05, 0.28, 0.35):
            Ka[None] = gui.slider_float('Ka (Ambient)', Ka[None], 0.0, 1.0)
            Kd[None] = gui.slider_float('Kd (Diffuse)', Kd[None], 0.0, 1.0)
            Ks[None] = gui.slider_float('Ks (Specular)', Ks[None], 0.0, 1.0)
            shininess[None] = gui.slider_float('N (Shininess)', shininess[None], 1.0, 128.0)

            gui.text("")
            gui.text("=== Bonus ===")
            blinn_phong_on = gui.checkbox("Blinn-Phong", blinn_phong_on)
            shadow_on = gui.checkbox("Hard Shadow", shadow_on)
            use_blinn_phong[None] = 1 if blinn_phong_on else 0
            use_shadow[None] = 1 if shadow_on else 0

        window.show()


if __name__ == '__main__':
    main()