def tool_dist_to_cad(lx, ly):
    dx1 = np.maximum(0.0, np.maximum(0.0 - lx, lx - 0.20))
    dy1 = np.maximum(0.0, np.maximum(-0.025 - ly, ly - 0.025))
    d1 = np.hypot(dx1, dy1)
    dx2 = np.maximum(0.0, np.maximum(0.15 - lx, lx - 0.20))
    dy2 = np.maximum(0.0, np.maximum(0.0 - ly, ly - 0.10))
    d2 = np.hypot(dx2, dy2)
    return np.minimum(d1, d2)


def build_tool_template():
    hx = np.linspace(0.005, 0.195, 20)
    hy = np.linspace(-0.020, 0.020, 5)
    gx1, gy1 = np.meshgrid(hx, hy)
    pts1 = np.column_stack((gx1.ravel(), gy1.ravel()))
    kx = np.linspace(0.155, 0.195, 5)
    ky = np.linspace(0.030, 0.095, 7)
    gx2, gy2 = np.meshgrid(kx, ky)
    pts2 = np.column_stack((gx2.ravel(), gy2.ravel()))
    return np.vstack((pts1, pts2))


def tool_chamfer_score(xy, tpl, x0, y0, theta):
    c = math.cos(theta)
    s = math.sin(theta)
    dx = xy[:, 0] - x0
    dy = xy[:, 1] - y0
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_fwd = tool_dist_to_cad(lx, ly)
    loss_fwd = float(np.mean(np.minimum(d_fwd, 0.03)))

    wx = x0 + c * tpl[:, 0] - s * tpl[:, 1]
    wy = y0 + s * tpl[:, 0] + c * tpl[:, 1]
    ddx = wx[:, None] - xy[None, :, 0]
    ddy = wy[:, None] - xy[None, :, 1]
    d_bwd = np.sqrt(np.min(ddx * ddx + ddy * ddy, axis=1))
    loss_bwd = float(np.mean(np.minimum(d_bwd, 0.03)))
    return loss_fwd + loss_bwd


def tool_fwd_score(xy, x0, y0, theta):
    c = math.cos(theta)
    s = math.sin(theta)
    dx = xy[:, 0] - x0
    dy = xy[:, 1] - y0
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_fwd = tool_dist_to_cad(lx, ly)
    return float(np.mean(np.minimum(d_fwd, 0.03)))


def fit_tool_2d(pts):
    z_vals = pts[:, 2]
    z_top = float(np.percentile(z_vals, 95))
    top_xy = pts[z_vals >= (z_top - 0.015), :2]
    if len(top_xy) < 20:
        top_xy = pts[:, :2]

    if len(top_xy) > 250:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(top_xy), size=250, replace=False)
        xy = top_xy[sel]
    else:
        xy = top_xy

    mx = float(np.mean(xy[:, 0]))
    my = float(np.mean(xy[:, 1]))
    cx = (0.0100 * 0.100 + 0.00375 * 0.175) / 0.01375
    cy = (0.0100 * 0.000 + 0.00375 * 0.0625) / 0.01375

    thetas = np.linspace(-math.radians(75.0), math.radians(75.0), 151)
    candidates = []

    for th in thetas:
        th_f = float(th)
        c = math.cos(th_f)
        s = math.sin(th_f)

        x0_c = mx - (c * cx - s * cy)
        y0_c = my - (s * cx + c * cy)
        sc_c = tool_fwd_score(xy, x0_c, y0_c, th_f)

        u = c * xy[:, 0] + s * xy[:, 1]
        v = -s * xy[:, 0] + c * xy[:, 1]
        u_lo = float(np.percentile(u, 1.0))
        u_hi = float(np.percentile(u, 99.0))
        v_lo = float(np.percentile(v, 1.0))
        v_hi = float(np.percentile(v, 99.0))
        x0_u = 0.5 * (u_lo + u_hi) - 0.10
        y0_v = 0.5 * ((v_lo + 0.025) + (v_hi - 0.10))
        x0_b = c * x0_u - s * y0_v
        y0_b = s * x0_u + c * y0_v
        sc_b = tool_fwd_score(xy, x0_b, y0_b, th_f)

        if sc_b <= sc_c:
            candidates.append((sc_b, x0_b, y0_b, th_f))
        else:
            candidates.append((sc_c, x0_c, y0_c, th_f))

    candidates.sort(key=lambda item: item[0])

    seeds = []
    for item in candidates:
        sc, x0, y0, th = item
        if len(seeds) == 0:
            seeds.append((x0, y0, th))
        elif all(abs(th - sth) > math.radians(3.0) for sx, sy, sth in seeds):
            seeds.append((x0, y0, th))
        if len(seeds) >= 6:
            break

    tpl = build_tool_template()
    best_score = float('inf')
    best_pose = (seeds[0][0], seeds[0][1], seeds[0][2])

    for sx, sy, sth in seeds:
        x0, y0, th = sx, sy, sth
        cur = tool_chamfer_score(xy, tpl, x0, y0, th)
        for dth, dxy in (
            (math.radians(2.0), 0.008),
            (math.radians(0.8), 0.003),
            (math.radians(0.3), 0.001),
            (math.radians(0.1), 0.0005),
        ):
            improved = True
            iters = 0
            while improved and iters < 20:
                improved = False
                iters += 1
                for ox, oy, oth in (
                    (dxy, 0.0, 0.0),
                    (-dxy, 0.0, 0.0),
                    (0.0, dxy, 0.0),
                    (0.0, -dxy, 0.0),
                    (0.0, 0.0, dth),
                    (0.0, 0.0, -dth),
                    (dxy, 0.0, dth),
                    (-dxy, 0.0, -dth),
                    (0.0, dxy, dth),
                    (0.0, -dxy, -dth),
                ):
                    nx0 = x0 + ox
                    ny0 = y0 + oy
                    nth = th + oth
                    val = tool_chamfer_score(xy, tpl, nx0, ny0, nth)
                    if val < cur - 1e-7:
                        cur = val
                        x0, y0, th = nx0, ny0, nth
                        improved = True
        if cur < best_score:
            best_score = cur
            best_pose = (x0, y0, th)

    return best_pose


def perceive(robot, ctx):
    pts_raw = robot.color_points('red')
    pts = np.asarray(pts_raw, dtype=float) if pts_raw is not None else np.zeros((0, 3), dtype=float)

    if pts.ndim == 2 and pts.shape[0] >= 10 and pts.shape[1] >= 3:
        x0, y0, yaw = fit_tool_2d(pts)
        tool_xyz = np.array([x0, y0, 0.025], dtype=float)
        tool_yaw = float(yaw)
    else:
        found = robot.find_color('red')
        if found is None:
            raise RuntimeError('Red tool not found')
        pos, yaw = found
        tool_xyz = np.array([float(pos[0]), float(pos[1]), 0.025], dtype=float)
        tool_yaw = float(yaw)

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_pos, cube_yaw = cube_res
    cube_xyz = np.asarray(cube_pos, dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = tool_yaw
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = float(cube_yaw)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])

    grasp_lx = 0.03
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0] + grasp_lx * c)
    gy = float(tool_xyz[1] + grasp_lx * s)
    gz = 0.025

    robot.open()
    for z_app in (0.15, 0.12):
        if robot.move([gx, gy, z_app], tool_yaw):
            break

    if not robot.move([gx, gy, gz], tool_yaw):
        raise RuntimeError('Failed to move to tool grasp pose')

    robot.close()

    for z_lift in (0.14, 0.12):
        if robot.move([gx, gy, z_lift], tool_yaw):
            break

    ctx['grasp_lx'] = grasp_lx
    ctx['grasp_xyz'] = np.array([gx, gy, gz], dtype=float)
    ctx['grasp_yaw'] = tool_yaw


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    grasp_lx = float(ctx.get('grasp_lx', 0.03))
    base_x = -0.615
    base_y = 0.0

    dx_b = float(cube_xyz[0] - base_x)
    dy_b = float(cube_xyz[1] - base_y)
    angle = math.atan2(dy_b, dx_b)
    u_pull = 0.15 - grasp_lx

    options = (
        (0.050, 0.058, 0.0),
        (0.042, 0.056, 0.0),
        (0.034, 0.052, 0.0),
        (0.030, 0.050, 0.0),
        (0.030, 0.050, math.radians(5.0)),
    )

    placed = False
    chosen_tcp_x = 0.0
    chosen_tcp_y = 0.0
    chosen_z = 0.028
    chosen_yaw = angle
    chosen_ux = math.cos(angle)
    chosen_uy = math.sin(angle)
    chosen_clearance = 0.050

    for clearance, v_target, alpha in options:
        hook_yaw = angle + alpha
        ux = math.cos(hook_yaw)
        uy = math.sin(hook_yaw)
        vx = -math.sin(hook_yaw)
        vy = math.cos(hook_yaw)

        u_cube = u_pull - clearance
        tcp_x = float(cube_xyz[0] - u_cube * ux - v_target * vx)
        tcp_y = float(cube_xyz[1] - u_cube * uy - v_target * vy)

        app_ok = False
        for z_app in (0.12, 0.10):
            if robot.move([tcp_x, tcp_y, z_app], hook_yaw):
                app_ok = True
                break

        if not app_ok:
            continue

        for z_hook in (0.028, 0.025):
            if robot.move([tcp_x, tcp_y, z_hook], hook_yaw):
                chosen_tcp_x = tcp_x
                chosen_tcp_y = tcp_y
                chosen_z = z_hook
                chosen_yaw = hook_yaw
                chosen_ux = math.cos(angle)
                chosen_uy = math.sin(angle)
                chosen_clearance = clearance
                placed = True
                break

        if placed:
            break

    if not placed:
        raise RuntimeError('Failed to place hook behind cube')

    ctx['hook_tcp_xy'] = np.array([chosen_tcp_x, chosen_tcp_y], dtype=float)
    ctx['hook_z'] = chosen_z
    ctx['hook_yaw'] = chosen_yaw
    ctx['pull_ux'] = chosen_ux
    ctx['pull_uy'] = chosen_uy
    ctx['hook_u_pull'] = u_pull
    ctx['hook_clearance'] = chosen_clearance


def pull(robot, ctx):
    tcp_xy = ctx['hook_tcp_xy']
    hook_z = float(ctx['hook_z'])
    hook_yaw = float(ctx['hook_yaw'])
    ux = float(ctx['pull_ux'])
    uy = float(ctx['pull_uy'])
    u_pull = float(ctx['hook_u_pull'])

    base_x = -0.615
    base_y = 0.0
    tx = float(tcp_xy[0])
    ty = float(tcp_xy[1])

    r_along = (tx - base_x) * ux + (ty - base_y) * uy
    target_cube_r = 0.42
    target_tcp_along = max(0.28, target_cube_r - max(0.05, u_pull - 0.02))
    pull_dist = max(0.0, r_along - target_tcp_along)

    step_size = 0.03
    num_steps = max(1, int(math.ceil(pull_dist / step_size)))

    last_x = tx
    last_y = ty
    for k in range(1, num_steps + 1):
        d = pull_dist * (k / float(num_steps))
        nx = tx - d * ux
        ny = ty - d * uy
        if robot.move([nx, ny, hook_z], hook_yaw):
            last_x = nx
            last_y = ny
        else:
            break

    for z_lift in (0.14, 0.12):
        if robot.move([last_x, last_y, z_lift], hook_yaw):
            break