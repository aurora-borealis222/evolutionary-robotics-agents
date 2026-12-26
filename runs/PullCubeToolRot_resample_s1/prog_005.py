def make_tool_template():
    hx = np.linspace(0.005, 0.195, 20)
    hy = np.linspace(-0.020, 0.020, 5)
    gx, gy = np.meshgrid(hx, hy, indexing='ij')
    handle_pts = np.column_stack([gx.ravel(), gy.ravel()])

    kx = np.linspace(0.155, 0.195, 5)
    ky = np.linspace(0.030, 0.095, 8)
    mx, my = np.meshgrid(kx, ky, indexing='ij')
    hook_pts = np.column_stack([mx.ravel(), my.ravel()])

    return np.vstack([handle_pts, hook_pts])


def chamfer_loss(yaw, mx, my, px, py, tx, ty):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = px - mx
    dy = py - my
    lx = c * dx + s * dy + 0.10
    ly = -s * dx + c * dy + 0.0375

    dx1 = np.maximum(0.0, np.maximum(-lx, lx - 0.20))
    dy1 = np.maximum(0.0, np.maximum(-0.025 - ly, ly - 0.025))
    d1 = dx1 * dx1 + dy1 * dy1

    dx2 = np.maximum(0.0, np.maximum(0.15 - lx, lx - 0.20))
    dy2 = np.maximum(0.0, np.maximum(-ly, ly - 0.10))
    d2 = dx2 * dx2 + dy2 * dy2

    d_obs = np.minimum(np.minimum(d1, d2), 0.0009)

    ex = tx[:, None] - lx[None, :]
    ey = ty[:, None] - ly[None, :]
    d_tpl = np.minimum(np.min(ex * ex + ey * ey, axis=1), 0.0009)

    return float(np.mean(d_obs) + np.mean(d_tpl))


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.array(cube_res[0], dtype=float)
    ctx['cube_xyz'] = cube_xyz

    raw_pts = robot.color_points('red')
    if raw_pts is None or len(raw_pts) < 10:
        red_res = robot.find_color('red')
        if red_res is None:
            raise RuntimeError('Red tool not found')
        ctx['tool_xyz'] = np.array(red_res[0], dtype=float)
        ctx['tool_yaw'] = float(red_res[1])
        return

    pts = np.asarray(raw_pts, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 10:
        red_res = robot.find_color('red')
        if red_res is None:
            raise RuntimeError('Red tool not found')
        ctx['tool_xyz'] = np.array(red_res[0], dtype=float)
        ctx['tool_yaw'] = float(red_res[1])
        return

    z_top = float(np.percentile(pts[:, 2], 95))
    top_mask = (pts[:, 2] >= z_top - 0.008) & (pts[:, 2] <= z_top + 0.008)
    if int(np.sum(top_mask)) < 40:
        top_mask = (pts[:, 2] >= z_top - 0.015) & (pts[:, 2] <= z_top + 0.015)
    if int(np.sum(top_mask)) >= 25:
        pts_2d = pts[top_mask, :2]
    else:
        pts_2d = pts[:, :2]

    tool_z = 0.025 if abs(z_top - 0.05) < 0.015 else (z_top - 0.025)

    cell = 0.005
    keys = np.floor(pts_2d / cell).astype(int)
    uniq_keys = np.unique(keys, axis=0)
    if len(uniq_keys) >= 15:
        p_grid = (uniq_keys + 0.5) * cell
    else:
        p_grid = pts_2d

    px = p_grid[:, 0]
    py = p_grid[:, 1]

    tpl = make_tool_template()
    tx = tpl[:, 0]
    ty = tpl[:, 1]

    angles = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 180, endpoint=False)
    cs = np.cos(angles)
    ss = np.sin(angles)
    us = px[:, None] * cs[None, :] + py[:, None] * ss[None, :]
    vs = -px[:, None] * ss[None, :] + py[:, None] * cs[None, :]
    u_lo = np.percentile(us, 0.5, axis=0)
    u_hi = np.percentile(us, 99.5, axis=0)
    v_lo = np.percentile(vs, 0.5, axis=0)
    v_hi = np.percentile(vs, 99.5, axis=0)
    areas = (u_hi - u_lo) * (v_hi - v_lo)
    yaw_box = float(angles[int(np.argmin(areas))])

    best_loss = float('inf')
    best_yaw = 0.0
    best_mx = float(np.median(px))
    best_my = float(np.median(py))

    for k in range(4):
        base_yaw = yaw_box + k * 0.5 * math.pi
        for offset in (-0.08, 0.0, 0.08):
            cand_yaw = base_yaw + offset
            c = math.cos(cand_yaw)
            s = math.sin(cand_yaw)
            u = c * px + s * py
            v = -s * px + c * py
            u_mid = 0.5 * (float(np.percentile(u, 0.5)) + float(np.percentile(u, 99.5)))
            v_mid = 0.5 * (float(np.percentile(v, 0.5)) + float(np.percentile(v, 99.5)))
            mx = c * u_mid - s * v_mid
            my = s * u_mid + c * v_mid
            loss = chamfer_loss(cand_yaw, mx, my, px, py, tx, ty)
            if loss < best_loss:
                best_loss = loss
                best_yaw = cand_yaw
                best_mx = mx
                best_my = my

    stages = [
        (0.04, 0.008),
        (0.02, 0.004),
        (0.008, 0.002),
        (0.003, 0.0008),
        (0.001, 0.0003),
    ]
    for ang_step, pos_step in stages:
        for it in range(6):
            improved = False
            for dyaw in (-ang_step, ang_step):
                cy = best_yaw + dyaw
                loss = chamfer_loss(cy, best_mx, best_my, px, py, tx, ty)
                if loss < best_loss:
                    best_loss = loss
                    best_yaw = cy
                    improved = True
            for dmx in (-pos_step, pos_step):
                cm = best_mx + dmx
                loss = chamfer_loss(best_yaw, cm, best_my, px, py, tx, ty)
                if loss < best_loss:
                    best_loss = loss
                    best_mx = cm
                    improved = True
            for dmy in (-pos_step, pos_step):
                cn = best_my + dmy
                loss = chamfer_loss(best_yaw, best_mx, cn, px, py, tx, ty)
                if loss < best_loss:
                    best_loss = loss
                    best_my = cn
                    improved = True
            if not improved:
                break

    best_yaw = (best_yaw + math.pi) % (2.0 * math.pi) - math.pi
    c = math.cos(best_yaw)
    s = math.sin(best_yaw)
    x0 = best_mx - (c * 0.10 - s * 0.0375)
    y0 = best_my - (s * 0.10 + c * 0.0375)

    ctx['tool_xyz'] = np.array([x0, y0, tool_z], dtype=float)
    ctx['tool_yaw'] = float(best_yaw)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])

    gx = 0.03
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    grasp_x = float(tool_xyz[0]) + gx * c
    grasp_y = float(tool_xyz[1]) + gx * s
    grasp_z = float(tool_xyz[2])

    robot.open()

    for dz in (0.10, 0.08, 0.06):
        if robot.move([grasp_x, grasp_y, grasp_z + dz], tool_yaw):
            break

    robot.move([grasp_x, grasp_y, grasp_z], tool_yaw)
    robot.close()

    z_lift = grasp_z + 0.10
    for zl in (0.15, 0.13, 0.11, 0.09):
        if robot.move([grasp_x, grasp_y, zl], tool_yaw):
            z_lift = zl
            break

    ctx['gx'] = gx
    ctx['z_lift'] = z_lift
    ctx['grasp_xy'] = np.array([grasp_x, grasp_y], dtype=float)


def hook(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    cube_xyz = ctx['cube_xyz']
    cube_xy = cube_xyz[:2].astype(float)
    cube_top = max(0.04, float(cube_xyz[2]) + 0.02)

    vec = cube_xy - base_xy
    d_cube = float(np.hypot(vec[0], vec[1]))
    u_dir = vec / d_cube
    v_dir = np.array([-u_dir[1], u_dir[0]], dtype=float)
    pull_yaw = math.atan2(float(u_dir[1]), float(u_dir[0]))

    gx = float(ctx['gx'])
    hook_inner_dist = 0.15 - gx
    hook_center_y = 0.0625

    z_lift = float(ctx['z_lift'])
    grasp_xy = ctx['grasp_xy']
    robot.move([float(grasp_xy[0]), float(grasp_xy[1]), z_lift], pull_yaw)

    z_pull_candidates = (float(cube_xyz[2]) + 0.010, float(cube_xyz[2]) + 0.012, 0.028)
    z_high_candidates = (0.14, 0.12, 0.10, max(0.085, cube_top + 0.045))
    clearances = (0.045, 0.040, 0.035, 0.030, 0.025)

    hooked = False
    chosen_xy = None
    chosen_z = 0.030
    chosen_clear = 0.040

    for clear in clearances:
        tcp_xy = cube_xy - (hook_inner_dist - clear) * u_dir - hook_center_y * v_dir
        hover_ok = False
        for zh in z_high_candidates:
            if robot.move([float(tcp_xy[0]), float(tcp_xy[1]), float(zh)], pull_yaw):
                hover_ok = True
                break
        if hover_ok:
            for zp in z_pull_candidates:
                if robot.move([float(tcp_xy[0]), float(tcp_xy[1]), float(zp)], pull_yaw):
                    hooked = True
                    chosen_xy = tcp_xy
                    chosen_z = float(zp)
                    chosen_clear = float(clear)
                    break
        if hooked:
            break

    if not hooked:
        for clear in clearances:
            tcp_xy = cube_xy - (hook_inner_dist - clear) * u_dir - hook_center_y * v_dir
            side_xy = cube_xy - (hook_inner_dist - clear) * u_dir - 0.16 * v_dir
            for zp in z_pull_candidates:
                if robot.move([float(side_xy[0]), float(side_xy[1]), float(zp)], pull_yaw):
                    if robot.move([float(tcp_xy[0]), float(tcp_xy[1]), float(zp)], pull_yaw):
                        hooked = True
                        chosen_xy = tcp_xy
                        chosen_z = float(zp)
                        chosen_clear = float(clear)
                        break
            if hooked:
                break

    if chosen_xy is None:
        chosen_clear = 0.040
        chosen_xy = cube_xy - (hook_inner_dist - chosen_clear) * u_dir - hook_center_y * v_dir
        chosen_z = 0.030

    ctx['base_xy'] = base_xy
    ctx['u_dir'] = u_dir
    ctx['pull_yaw'] = pull_yaw
    ctx['d_cube'] = d_cube
    ctx['tcp_behind_xy'] = chosen_xy
    ctx['z_pull'] = chosen_z
    ctx['back_clearance'] = chosen_clear


def pull(robot, ctx):
    base_xy = ctx['base_xy']
    u_dir = ctx['u_dir']
    pull_yaw = float(ctx['pull_yaw'])
    d_cube = float(ctx['d_cube'])
    start_xy = ctx['tcp_behind_xy']
    z_pull = float(ctx['z_pull'])
    back_clearance = float(ctx['back_clearance'])

    d_target = 0.45
    pull_dist = max(0.05, (d_cube - d_target) + (back_clearance - 0.02))
    r_start = float(np.hypot(start_xy[0] - base_xy[0], start_xy[1] - base_xy[1]))
    max_pull = max(0.0, r_start - 0.28)
    pull_dist = min(pull_dist, max_pull)

    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    for i in range(1, n_steps + 1):
        frac = float(i) / float(n_steps)
        xy = start_xy - (frac * pull_dist) * u_dir
        ok = robot.move([float(xy[0]), float(xy[1]), z_pull], pull_yaw)
        if not ok:
            ok = robot.move([float(xy[0]), float(xy[1]), z_pull + 0.005], pull_yaw)
            if not ok:
                break