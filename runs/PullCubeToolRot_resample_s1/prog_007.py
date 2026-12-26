def wrap_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def lshape_cost(theta, cx, cy, px, py):
    c = math.cos(theta)
    s = math.sin(theta)
    dx = px - cx
    dy = py - cy
    u = c * dx + s * dy + 0.1
    v = -s * dx + c * dy + 0.0375

    du1 = np.maximum(0.0, np.maximum(-u, u - 0.2))
    dv1 = np.maximum(0.0, np.maximum(-0.025 - v, v - 0.025))
    d1 = du1 * du1 + dv1 * dv1

    du2 = np.maximum(0.0, np.maximum(0.15 - u, u - 0.2))
    dv2 = np.maximum(0.0, np.maximum(-0.025 - v, v - 0.1))
    d2 = du2 * du2 + dv2 * dv2

    dist_sq = np.minimum(d1, d2)
    base_cost = float(np.mean(np.minimum(dist_sq, 0.04 * 0.04)))

    u_lo, u_hi = np.percentile(u, [0.5, 99.5])
    v_lo, v_hi = np.percentile(v, [0.5, 99.5])
    u_mid = 0.5 * (u_lo + u_hi)
    v_mid = 0.5 * (v_lo + v_hi)
    tie = 1e-3 * ((u_mid - 0.1) ** 2 + (v_mid - 0.0375) ** 2)
    return base_cost + tie


def fit_lshape_2d(points):
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] == 0:
        return None

    z_vals = pts[:, 2]
    z_med = float(np.median(z_vals))
    mask = np.abs(z_vals - z_med) <= 0.045
    if np.sum(mask) >= 10:
        pts = pts[mask]

    xy = pts[:, :2]
    n_pts = xy.shape[0]
    if n_pts > 700:
        idx = np.linspace(0, n_pts - 1, 700, dtype=int)
        sub = xy[idx]
    else:
        sub = xy

    sx = sub[:, 0]
    sy = sub[:, 1]

    best_cost = float('inf')
    best_theta = 0.0
    best_cx = float(np.mean(sx))
    best_cy = float(np.mean(sy))

    for deg in range(-180, 180, 4):
        theta = math.radians(deg)
        c = math.cos(theta)
        s = math.sin(theta)
        u0 = c * sx + s * sy
        v0 = -s * sx + c * sy
        u_lo, u_hi = np.percentile(u0, [0.5, 99.5])
        v_lo, v_hi = np.percentile(v0, [0.5, 99.5])
        u_mid = 0.5 * (u_lo + u_hi)
        v_mid = 0.5 * (v_lo + v_hi)
        cx = c * u_mid - s * v_mid
        cy = s * u_mid + c * v_mid
        cost = lshape_cost(theta, cx, cy, sx, sy)
        if cost < best_cost:
            best_cost = cost
            best_theta = theta
            best_cx = cx
            best_cy = cy

    if n_pts > 2500:
        idx = np.linspace(0, n_pts - 1, 2500, dtype=int)
        fine_xy = xy[idx]
    else:
        fine_xy = xy
    px = fine_xy[:, 0]
    py = fine_xy[:, 1]

    best_cost = lshape_cost(best_theta, best_cx, best_cy, px, py)

    scales = [
        (math.radians(2.0), 0.008),
        (math.radians(1.0), 0.004),
        (math.radians(0.4), 0.0015),
        (math.radians(0.15), 0.0006),
        (math.radians(0.05), 0.0002),
    ]

    for d_ang, d_pos in scales:
        for iter_idx in range(6):
            improved = False
            candidates = [
                (best_theta + d_ang, best_cx, best_cy),
                (best_theta - d_ang, best_cx, best_cy),
                (best_theta, best_cx + d_pos, best_cy),
                (best_theta, best_cx - d_pos, best_cy),
                (best_theta, best_cx, best_cy + d_pos),
                (best_theta, best_cx, best_cy - d_pos),
            ]
            for cand_t, cand_x, cand_y in candidates:
                cost = lshape_cost(cand_t, cand_x, cand_y, px, py)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_theta = cand_t
                    best_cx = cand_x
                    best_cy = cand_y
                    improved = True
            if not improved:
                break

    best_theta = wrap_angle(best_theta)
    c = math.cos(best_theta)
    s = math.sin(best_theta)
    ox = best_cx - (0.1 * c - 0.0375 * s)
    oy = best_cy - (0.1 * s + 0.0375 * c)
    return np.array([ox, oy, 0.025], dtype=float), float(best_theta)


def tcp_for_hook_point(local_u, local_v, yaw, target_xy, u_grasp):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = float(target_xy[0]) - (local_u - u_grasp) * c + local_v * s
    ty = float(target_xy[1]) - (local_u - u_grasp) * s - local_v * c
    return tx, ty


def move_linear(robot, start_xy, end_xy, z, yaw, step_size=0.04):
    dx = end_xy[0] - start_xy[0]
    dy = end_xy[1] - start_xy[1]
    dist = math.hypot(dx, dy)
    steps = max(2, int(math.ceil(dist / step_size)))
    last_xy = [float(start_xy[0]), float(start_xy[1])]
    for i in range(1, steps + 1):
        frac = float(i) / float(steps)
        wx = start_xy[0] + frac * dx
        wy = start_xy[1] + frac * dy
        if not robot.move([wx, wy, z], yaw):
            return False, last_xy
        last_xy = [wx, wy]
    return True, last_xy


def perceive(robot, ctx):
    pts = robot.color_points('red')
    fit = None
    if pts is not None:
        pts_arr = np.asarray(pts, dtype=float)
        if pts_arr.ndim == 2 and pts_arr.shape[0] >= 10:
            fit = fit_lshape_2d(pts_arr)

    if fit is not None:
        tool_xyz, tool_yaw = fit
    else:
        red = robot.find_color('red')
        if red is None:
            tool_xyz = np.array([0.0, 0.0, 0.025], dtype=float)
            tool_yaw = 0.0
        else:
            tool_xyz = np.asarray(red[0], dtype=float)
            tool_xyz[2] = 0.025
            tool_yaw = wrap_angle(float(red[1]))

    cube = robot.find_color('blue')
    if cube is None:
        cube_xyz = np.array([0.25, 0.0, 0.02], dtype=float)
    else:
        cube_xyz = np.asarray(cube[0], dtype=float)

    ctx['tool_xyz'] = np.asarray(tool_xyz, dtype=float)
    ctx['tool_yaw'] = float(tool_yaw)
    ctx['cube_xyz'] = np.asarray(cube_xyz, dtype=float)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = ctx['tool_yaw']
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)

    z_carry = 0.14
    z_grasp = 0.025
    robot.open()

    chosen_u = 0.035
    for u_cand in [0.035, 0.045, 0.055, 0.028]:
        gx = float(tool_xyz[0]) + u_cand * c
        gy = float(tool_xyz[1]) + u_cand * s
        if robot.move([gx, gy, z_carry], tool_yaw):
            if robot.move([gx, gy, z_grasp], tool_yaw):
                chosen_u = u_cand
                break
            robot.move([gx, gy, z_carry], tool_yaw)

    robot.close()
    gx = float(tool_xyz[0]) + chosen_u * c
    gy = float(tool_xyz[1]) + chosen_u * s
    robot.move([gx, gy, z_carry], tool_yaw)

    ctx['u_grasp'] = chosen_u
    ctx['z_carry'] = z_carry
    ctx['z_hook'] = 0.027


def hook_cube_at(robot, cube_xyz, u_grasp, z_carry, z_hook):
    base_x = -0.615
    base_y = 0.0
    dx = float(cube_xyz[0]) - base_x
    dy = float(cube_xyz[1]) - base_y
    dir_angle = math.atan2(dy, dx)

    candidates = [
        (0.102, 0.058, math.radians(8.0)),
        (0.102, 0.058, 0.0),
        (0.110, 0.058, math.radians(5.0)),
        (0.112, 0.058, 0.0),
        (0.118, 0.060, 0.0),
        (0.123, 0.062, 0.0),
    ]

    for u_behind, v_pocket, alpha in candidates:
        hook_yaw = wrap_angle(dir_angle + alpha)
        tx, ty = tcp_for_hook_point(u_behind, v_pocket, hook_yaw, cube_xyz[:2], u_grasp)
        if robot.move([tx, ty, z_carry], hook_yaw):
            if robot.move([tx, ty, z_hook], hook_yaw):
                return True, {
                    'hook_yaw': hook_yaw,
                    'hook_u_behind': u_behind,
                    'hook_v_pocket': v_pocket,
                    'dir_angle': dir_angle,
                    'hook_tcp_xy': np.array([tx, ty], dtype=float),
                }
            robot.move([tx, ty, z_carry], hook_yaw)

    return False, None


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    u_grasp = ctx.get('u_grasp', 0.035)
    z_carry = ctx.get('z_carry', 0.14)
    z_hook = ctx.get('z_hook', 0.027)

    ok, info = hook_cube_at(robot, cube_xyz, u_grasp, z_carry, z_hook)
    if ok:
        ctx['hook_yaw'] = info['hook_yaw']
        ctx['hook_u_behind'] = info['hook_u_behind']
        ctx['hook_v_pocket'] = info['hook_v_pocket']
        ctx['dir_angle'] = info['dir_angle']
        ctx['hook_tcp_xy'] = info['hook_tcp_xy']
    else:
        base_x = -0.615
        base_y = 0.0
        dir_angle = math.atan2(float(cube_xyz[1]) - base_y, float(cube_xyz[0]) - base_x)
        tx, ty = tcp_for_hook_point(0.115, 0.06, dir_angle, cube_xyz[:2], u_grasp)
        ctx['hook_yaw'] = dir_angle
        ctx['hook_u_behind'] = 0.115
        ctx['hook_v_pocket'] = 0.06
        ctx['dir_angle'] = dir_angle
        ctx['hook_tcp_xy'] = np.array([tx, ty], dtype=float)


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    u_grasp = ctx.get('u_grasp', 0.035)
    z_carry = ctx.get('z_carry', 0.14)
    z_hook = ctx.get('z_hook', 0.027)
    hook_yaw = ctx['hook_yaw']
    v_pocket = ctx.get('hook_v_pocket', 0.058)
    dir_angle = ctx['dir_angle']
    start_xy = ctx['hook_tcp_xy']

    target_dist = 0.43
    target_cube_xy = [
        base_x + target_dist * math.cos(dir_angle),
        base_y + target_dist * math.sin(dir_angle),
    ]
    end_tx, end_ty = tcp_for_hook_point(0.13, v_pocket, hook_yaw, target_cube_xy, u_grasp)

    ok, last_xy = move_linear(robot, start_xy, [end_tx, end_ty], z_hook, hook_yaw, step_size=0.04)
    if not ok:
        fallback_dist = 0.50
        fb_cube_xy = [
            base_x + fallback_dist * math.cos(dir_angle),
            base_y + fallback_dist * math.sin(dir_angle),
        ]
        fb_tx, fb_ty = tcp_for_hook_point(0.13, v_pocket, hook_yaw, fb_cube_xy, u_grasp)
        ok2, last_xy = move_linear(robot, last_xy, [fb_tx, fb_ty], z_hook, hook_yaw, step_size=0.04)

    robot.move([last_xy[0], last_xy[1], z_carry], hook_yaw)

    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.asarray(check[0], dtype=float)
        cur_dist = math.hypot(float(new_cube[0]) - base_x, float(new_cube[1]) - base_y)
        if cur_dist >= 0.56:
            hook_ok, info = hook_cube_at(robot, new_cube, u_grasp, z_carry, z_hook)
            if hook_ok:
                n_yaw = info['hook_yaw']
                n_dir = info['dir_angle']
                n_vp = info['hook_v_pocket']
                n_start = info['hook_tcp_xy']
                n_target = [
                    base_x + 0.43 * math.cos(n_dir),
                    base_y + 0.43 * math.sin(n_dir),
                ]
                n_end_x, n_end_y = tcp_for_hook_point(0.13, n_vp, n_yaw, n_target, u_grasp)
                ok3, n_last = move_linear(robot, n_start, [n_end_x, n_end_y], z_hook, n_yaw, step_size=0.04)
                robot.move([n_last[0], n_last[1], z_carry], n_yaw)