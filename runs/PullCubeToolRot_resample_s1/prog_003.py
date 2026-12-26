def dist_to_lshape(du, dv):
    dx1 = np.maximum(0.0, np.maximum(-du, du - 0.2))
    dy1 = np.maximum(0.0, np.maximum(-0.025 - dv, dv - 0.025))
    d1 = dx1 * dx1 + dy1 * dy1
    dx2 = np.maximum(0.0, np.maximum(0.15 - du, du - 0.2))
    dy2 = np.maximum(0.0, np.maximum(-dv, dv - 0.1))
    d2 = dx2 * dx2 + dy2 * dy2
    return np.minimum(d1, d2)


def wrap_angle(ang):
    return math.atan2(math.sin(ang), math.cos(ang))


def score_lshape_pose(ox, oy, yaw, obs_xy, cad_u, cad_v, cap):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = obs_xy[:, 0] - ox
    dy = obs_xy[:, 1] - oy
    du = c * dx + s * dy
    dv = -s * dx + c * dy
    d_o2c = np.minimum(dist_to_lshape(du, dv), cap)
    ru = cad_u[:, None] - du[None, :]
    rv = cad_v[:, None] - dv[None, :]
    d_c2o = np.minimum(np.min(ru * ru + rv * rv, axis=1), cap)
    return float(np.mean(d_o2c) + np.mean(d_c2o))


def estimate_origin_for_yaw(yaw, obs_xy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    u = c * obs_xy[:, 0] + s * obs_xy[:, 1]
    v = -s * obs_xy[:, 0] + c * obs_xy[:, 1]
    if len(u) >= 40:
        u_min = float(np.percentile(u, 0.5))
        u_max = float(np.percentile(u, 99.5))
        v_min = float(np.percentile(v, 0.5))
        v_max = float(np.percentile(v, 99.5))
    else:
        u_min = float(np.min(u))
        u_max = float(np.max(u))
        v_min = float(np.min(v))
        v_max = float(np.max(v))
    u0 = 0.5 * (u_min + u_max - 0.20)
    v0 = 0.5 * (v_min + v_max - 0.075)
    ox = c * u0 - s * v0
    oy = s * u0 + c * v0
    return ox, oy


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz = np.array(cube_res[0], dtype=float)
    else:
        cube_xyz = np.array([0.0, 0.0, 0.02], dtype=float)

    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 5:
        red_res = robot.find_color('red')
        if red_res is not None:
            tool_xyz = np.array(red_res[0], dtype=float)
            tool_yaw = float(red_res[1])
        else:
            tool_xyz = np.array([0.0, 0.0, 0.025], dtype=float)
            tool_yaw = 0.0
        ctx['tool_xyz'] = tool_xyz
        ctx['tool_yaw'] = wrap_angle(tool_yaw)
        ctx['cube_xyz'] = cube_xyz
        return

    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]

    z_high = float(np.percentile(pts[:, 2], 98))
    if abs(z_high - 0.05) < 0.015:
        tool_z = 0.025
    else:
        tool_z = z_high - 0.025

    kept_z = pts[pts[:, 2] >= z_high - 0.048]
    if len(kept_z) >= 10:
        pts = kept_z

    med_xy = np.median(pts[:, :2], axis=0)
    dists = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    kept_xy = pts[dists <= 0.25]
    if len(kept_xy) >= 10:
        pts = kept_xy

    xy = pts[:, :2]
    coarse_step = max(1, len(xy) // 180)
    obs_coarse = xy[::coarse_step]
    fine_step = max(1, len(xy) // 360)
    obs_fine = xy[::fine_step]

    hu = np.linspace(0.004, 0.196, 20)
    hv = np.linspace(-0.021, 0.021, 5)
    hgu, hgv = np.meshgrid(hu, hv)
    ku = np.linspace(0.154, 0.196, 5)
    kv = np.linspace(0.028, 0.096, 7)
    kgu, kgv = np.meshgrid(ku, kv)
    cad_u = np.concatenate([hgu.ravel(), kgu.ravel()])
    cad_v = np.concatenate([hgv.ravel(), kgv.ravel()])

    coarse_angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    scored = []
    for ang in coarse_angles:
        yaw = float(ang)
        ox, oy = estimate_origin_for_yaw(yaw, obs_coarse)
        sc = score_lshape_pose(ox, oy, yaw, obs_coarse, cad_u, cad_v, 0.0025)
        scored.append((sc, yaw, ox, oy))
    scored.sort(key=lambda item: item[0])

    candidates = []
    for item in scored:
        sc, yaw, ox, oy = item
        far_enough = True
        for chosen in candidates:
            if abs(wrap_angle(yaw - chosen[1])) < math.radians(12.0):
                far_enough = False
                break
        if far_enough:
            candidates.append(item)
        if len(candidates) >= 3:
            break

    best_score = float('inf')
    best_ox = candidates[0][2]
    best_oy = candidates[0][3]
    best_yaw = candidates[0][1]

    levels = [
        (math.radians(2.0), 0.005, 0.0009),
        (math.radians(0.5), 0.002, 0.0004),
        (math.radians(0.15), 0.0005, 0.0004),
    ]

    for cand in candidates:
        cur_yaw = cand[1]
        cur_ox, cur_oy = estimate_origin_for_yaw(cur_yaw, obs_fine)
        cur_sc = score_lshape_pose(cur_ox, cur_oy, cur_yaw, obs_fine, cad_u, cad_v, 0.0009)
        for ang_step, xy_step, cap in levels:
            cur_sc = score_lshape_pose(cur_ox, cur_oy, cur_yaw, obs_fine, cad_u, cad_v, cap)
            improved_ang = True
            for round_idx in range(4):
                if not improved_ang:
                    break
                improved_ang = False
                yaw_base = cur_yaw
                for k in (-3, -2, -1, 1, 2, 3):
                    tyaw = wrap_angle(yaw_base + k * ang_step)
                    sc = score_lshape_pose(cur_ox, cur_oy, tyaw, obs_fine, cad_u, cad_v, cap)
                    if sc < cur_sc:
                        cur_sc = sc
                        cur_yaw = tyaw
                        improved_ang = True
            for round_idx in range(5):
                improved_xy = False
                ox_base = cur_ox
                oy_base = cur_oy
                for ix in (-1, 0, 1):
                    for iy in (-1, 0, 1):
                        if ix == 0 and iy == 0:
                            continue
                        tox = ox_base + ix * xy_step
                        toy = oy_base + iy * xy_step
                        sc = score_lshape_pose(tox, toy, cur_yaw, obs_fine, cad_u, cad_v, cap)
                        if sc < cur_sc:
                            cur_sc = sc
                            cur_ox = tox
                            cur_oy = toy
                            improved_xy = True
                if not improved_xy:
                    break
        if cur_sc < best_score:
            best_score = cur_sc
            best_ox = cur_ox
            best_oy = cur_oy
            best_yaw = cur_yaw

    ctx['tool_xyz'] = np.array([best_ox, best_oy, tool_z], dtype=float)
    ctx['tool_yaw'] = float(wrap_angle(best_yaw))
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    grasp_x = 0.035
    gx = float(tool_xyz[0] + grasp_x * math.cos(tool_yaw))
    gy = float(tool_xyz[1] + grasp_x * math.sin(tool_yaw))
    gz = float(tool_xyz[2])
    z_above = gz + 0.12

    ctx['grasp_x'] = grasp_x
    ctx['grasp_z'] = gz

    robot.open()
    robot.move([gx, gy, z_above], tool_yaw)
    ok = robot.move([gx, gy, gz], tool_yaw)
    if not ok:
        robot.move([gx, gy, gz + 0.005], tool_yaw)
    robot.close()
    robot.move([gx, gy, z_above + 0.02], tool_yaw)


def compute_hook_tcp(cx, cy, grasp_x, px, py, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - (px - grasp_x) * c + py * s
    ty = cy - (px - grasp_x) * s - py * c
    return float(tx), float(ty)


def move_to_hook_pose(robot, cx, cy, grasp_x, base_x, base_y):
    radial_yaw = math.atan2(cy - base_y, cx - base_x)
    px_options = (0.105, 0.115, 0.122)
    py_options = (0.0625, 0.058, 0.068)
    yaw_options = (radial_yaw, 0.0, wrap_angle(radial_yaw + 0.08), wrap_angle(radial_yaw - 0.08))
    lift_options = (0.16, 0.13, 0.11)
    hook_z_options = (0.030, 0.028, 0.033, 0.036)

    for yaw in yaw_options:
        for px in px_options:
            for py in py_options:
                tx, ty = compute_hook_tcp(cx, cy, grasp_x, px, py, yaw)
                lifted_ok = False
                for z_lift in lift_options:
                    if robot.move([tx, ty, z_lift], yaw):
                        lifted_ok = True
                        break
                if not lifted_ok:
                    continue
                for z_hook in hook_z_options:
                    if robot.move([tx, ty, z_hook], yaw):
                        return True, np.array([tx, ty, z_hook], dtype=float), yaw, px
    return False, None, radial_yaw, 0.105


def hook(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx['cube_xyz']
    grasp_x = float(ctx.get('grasp_x', 0.035))
    cx = float(cube_xyz[0])
    cy = float(cube_xyz[1])

    ok, tcp_xyz, hook_yaw, hook_px = move_to_hook_pose(robot, cx, cy, grasp_x, base_x, base_y)
    if not ok:
        hook_yaw = math.atan2(cy - base_y, cx - base_x)
        tx, ty = compute_hook_tcp(cx, cy, grasp_x, 0.11, 0.0625, hook_yaw)
        tcp_xyz = np.array([tx, ty, 0.030], dtype=float)
        hook_px = 0.11
        robot.move([tx, ty, 0.14], hook_yaw)
        robot.move([tx, ty, 0.030], hook_yaw)

    ctx['hook_yaw'] = float(hook_yaw)
    ctx['hook_tcp'] = tcp_xyz
    ctx['hook_px'] = float(hook_px)


def execute_pull_motion(robot, start_tcp, hook_yaw, cx, cy, hook_px, base_x, base_y):
    ux = math.cos(hook_yaw)
    uy = math.sin(hook_yaw)
    d_cube = math.hypot(cx - base_x, cy - base_y)
    gap = max(0.0, 0.15 - 0.02 - hook_px)
    target_d = 0.45
    pull_dist = max(0.0, d_cube - target_d) + gap + 0.02
    n_steps = max(1, int(math.ceil(pull_dist / 0.03)))
    cur_x = float(start_tcp[0])
    cur_y = float(start_tcp[1])
    cur_z = float(start_tcp[2])
    last_tcp = np.array([cur_x, cur_y, cur_z], dtype=float)
    for idx in range(1, n_steps + 1):
        frac = float(idx) / float(n_steps)
        dist = pull_dist * frac
        nx = cur_x - ux * dist
        ny = cur_y - uy * dist
        if not robot.move([nx, ny, cur_z], hook_yaw):
            break
        last_tcp = np.array([nx, ny, cur_z], dtype=float)
    return last_tcp


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx['cube_xyz']
    grasp_x = float(ctx.get('grasp_x', 0.035))
    hook_yaw = float(ctx.get('hook_yaw', math.atan2(cube_xyz[1] - base_y, cube_xyz[0] - base_x)))
    hook_tcp = np.array(ctx['hook_tcp'], dtype=float)
    hook_px = float(ctx.get('hook_px', 0.105))

    cur_tcp = execute_pull_motion(
        robot,
        hook_tcp,
        hook_yaw,
        float(cube_xyz[0]),
        float(cube_xyz[1]),
        hook_px,
        base_x,
        base_y,
    )

    for retry in range(2):
        cube_res = robot.find_color('blue')
        if cube_res is None:
            break
        new_cube = np.array(cube_res[0], dtype=float)
        new_cx = float(new_cube[0])
        new_cy = float(new_cube[1])
        new_d = math.hypot(new_cx - base_x, new_cy - base_y)
        if new_d < 0.56:
            ctx['cube_xyz'] = new_cube
            break
        robot.move([float(cur_tcp[0]), float(cur_tcp[1]), 0.15], hook_yaw)
        ok, new_tcp, new_yaw, new_px = move_to_hook_pose(robot, new_cx, new_cy, grasp_x, base_x, base_y)
        if not ok:
            break
        cur_tcp = execute_pull_motion(
            robot,
            new_tcp,
            new_yaw,
            new_cx,
            new_cy,
            new_px,
            base_x,
            base_y,
        )
        hook_yaw = new_yaw
        ctx['hook_yaw'] = float(new_yaw)
        ctx['hook_tcp'] = cur_tcp
        ctx['hook_px'] = float(new_px)
        ctx['cube_xyz'] = new_cube