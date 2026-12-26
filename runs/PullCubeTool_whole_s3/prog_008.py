def cube_half_extent(yaw, cube_yaw):
    d = yaw - cube_yaw
    return 0.02 * (abs(math.cos(d)) + abs(math.sin(d)))


def tcp_for_hook(cx, cy, l_in, hook_dy, margin, yaw, cube_yaw):
    half_ext = cube_half_extent(yaw, cube_yaw)
    r_hook = l_in - (half_ext + margin)
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - r_hook * c + hook_dy * s
    ty = cy - r_hook * s - hook_dy * c
    return tx, ty


def try_move(robot, ctx, xyz, yaw, allow_interp=True, max_step=0.14):
    target = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
    yaw = float(yaw)
    if robot.move(target, yaw):
        ctx['tcp_xyz'] = list(target)
        ctx['tcp_yaw'] = yaw
        return True
    if not allow_interp or 'tcp_xyz' not in ctx:
        return False
    cur = ctx['tcp_xyz']
    cur_yaw = float(ctx.get('tcp_yaw', yaw))
    dist = math.sqrt(
        (target[0] - cur[0]) ** 2
        + (target[1] - cur[1]) ** 2
        + (target[2] - cur[2]) ** 2
    )
    dyaw = yaw - cur_yaw
    steps = max(int(math.ceil(dist / max_step)), int(math.ceil(abs(dyaw) / 0.25)), 1)
    if steps <= 1:
        return False
    for i in range(1, steps + 1):
        t = i / float(steps)
        mid = [
            cur[0] + (target[0] - cur[0]) * t,
            cur[1] + (target[1] - cur[1]) * t,
            cur[2] + (target[2] - cur[2]) * t,
        ]
        myaw = cur_yaw + dyaw * t
        if not robot.move(mid, myaw):
            return False
        ctx['tcp_xyz'] = list(mid)
        ctx['tcp_yaw'] = myaw
    return True


def reach_hook_pose(robot, ctx, cx, cy, cube_yaw, l_in, tz, lift_z, down_z):
    base_x = -0.615
    base_y = 0.0
    dx_base = cx - base_x
    dy_base = cy - base_y
    phi = math.atan2(dy_base, dx_base)

    lz_list = []
    for lz in (lift_z, tz + 0.080, tz + 0.065, tz + 0.052):
        if all(abs(lz - prev) > 0.008 for prev in lz_list):
            lz_list.append(lz)

    dz_list = [down_z, tz + 0.014, tz + 0.020]

    center_dy = 0.0625
    group0 = []
    for margin in (0.022, 0.015):
        hx, hy = tcp_for_hook(cx, cy, l_in, center_dy, margin, 0.0, cube_yaw)
        group0.append((math.hypot(hx - base_x, hy - base_y), hx, hy, 0.0, center_dy))

    group1 = []
    for margin in (0.020, 0.013):
        for hook_dy in (center_dy, 0.056, 0.068):
            r_est = l_in - (0.024 + margin)
            alpha = math.atan2(hook_dy, max(r_est, 0.01))
            yaw_opt = max(-1.15, min(1.15, phi - alpha))
            for frac in (0.35, 0.65, 1.0):
                yaw = yaw_opt * frac
                half_ext = cube_half_extent(yaw, cube_yaw)
                handle_clr = (hook_dy - half_ext) - 0.025
                tip_clr = 0.100 - (hook_dy + half_ext)
                if handle_clr < 0.006 or tip_clr < 0.006:
                    continue
                hx, hy = tcp_for_hook(cx, cy, l_in, hook_dy, margin, yaw, cube_yaw)
                group1.append((math.hypot(hx - base_x, hy - base_y), hx, hy, yaw, hook_dy))
    group1.sort(key=lambda item: item[0])

    group2 = []
    hx0, hy0 = tcp_for_hook(cx, cy, l_in, center_dy, 0.008, 0.0, cube_yaw)
    group2.append((math.hypot(hx0 - base_x, hy0 - base_y), hx0, hy0, 0.0, center_dy))
    for margin in (0.009, 0.005):
        for hook_dy in (center_dy, 0.068, 0.072, 0.052):
            r_est = l_in - (0.024 + margin)
            alpha = math.atan2(hook_dy, max(r_est, 0.01))
            yaw_opt = max(-1.15, min(1.15, phi - alpha))
            for frac in (0.5, 0.8, 1.0):
                yaw = yaw_opt * frac
                half_ext = cube_half_extent(yaw, cube_yaw)
                handle_clr = (hook_dy - half_ext) - 0.025
                tip_clr = 0.100 - (hook_dy + half_ext)
                if handle_clr < 0.003 or tip_clr < 0.003:
                    continue
                hx, hy = tcp_for_hook(cx, cy, l_in, hook_dy, margin, yaw, cube_yaw)
                group2.append((math.hypot(hx - base_x, hy - base_y), hx, hy, yaw, hook_dy))
    group2.sort(key=lambda item: item[0])

    ordered = group0 + group1[:18] + group2[:12]

    seen = []
    filtered = []
    for item in ordered:
        hx, hy, yaw = item[1], item[2], item[3]
        dup = False
        for sx, sy, syaw in seen:
            if abs(hx - sx) < 0.006 and abs(hy - sy) < 0.006 and abs(yaw - syaw) < 0.04:
                dup = True
                break
        if not dup:
            seen.append((hx, hy, yaw))
            filtered.append(item)

    for idx, item in enumerate(filtered):
        hx, hy, yaw, eff_dy = item[1], item[2], item[3], item[4]
        use_interp = idx < 12
        for lz in lz_list:
            if try_move(robot, ctx, [hx, hy, lz], yaw, allow_interp=use_interp):
                for dz in dz_list:
                    if try_move(robot, ctx, [hx, hy, dz], yaw, allow_interp=False):
                        return (hx, hy, yaw, eff_dy, lz, dz)
                try_move(robot, ctx, [hx, hy, lz], yaw, allow_interp=False)
                break
    return None


def compute_pull_direction_and_dist(hook_x, hook_y, hook_yaw, hook_dy, l_in, base_x, base_y, attempt):
    cube_est_x = hook_x + l_in * math.cos(hook_yaw) - hook_dy * math.sin(hook_yaw)
    cube_est_y = hook_y + l_in * math.sin(hook_yaw) + hook_dy * math.cos(hook_yaw)
    px = cube_est_x - base_x
    py = cube_est_y - base_y
    phi = math.atan2(py, px)

    if hook_yaw >= 0.0:
        if cube_est_y > 0.0:
            theta = math.pi + min(hook_yaw, phi)
            dir_x = math.cos(theta)
            dir_y = math.sin(theta)
        else:
            dir_x = -1.0
            dir_y = 0.0
    else:
        dir_x = -math.cos(hook_yaw)
        dir_y = -math.sin(hook_yaw)

    desired_dist = 0.44
    p_dot_d = px * dir_x + py * dir_y
    p_sq = px * px + py * py
    if p_dot_d >= 0.0:
        return dir_x, dir_y, 0.0

    disc = p_dot_d * p_dot_d - (p_sq - desired_dist * desired_dist)
    if disc >= 0.0:
        pull_dist = -p_dot_d - math.sqrt(disc)
    else:
        min_dist = math.sqrt(max(0.0, p_sq - p_dot_d * p_dot_d))
        if min_dist < 0.50 or attempt >= 2:
            pull_dist = -p_dot_d
        else:
            pull_dist = min(max(0.24, -p_dot_d * 0.55), 0.36)

    pull_dist = max(0.0, min(pull_dist, 0.58))
    return dir_x, dir_y, pull_dist


def clear_and_find_cube(robot, ctx, curr_x, curr_y, hook_yaw, tz, lift_z, base_x):
    clear_z = max(lift_z, tz + 0.095)
    for cz in (clear_z, tz + 0.080, lift_z):
        if try_move(robot, ctx, [curr_x, curr_y, cz], hook_yaw, allow_interp=False):
            lift_z = cz
            break

    retreat_poses = [
        (curr_x - 0.05, curr_y - 0.08, lift_z),
        (curr_x - 0.05, curr_y, lift_z),
        (curr_x, curr_y, tz + 0.13),
    ]
    for rx, ry, rz in retreat_poses:
        if try_move(robot, ctx, [rx, ry, rz], hook_yaw, allow_interp=False):
            lift_z = rz
            curr_x, curr_y = rx, ry
            break

    res = robot.find_color('blue')
    if res is not None:
        return res, lift_z

    park_poses = [
        (max(base_x + 0.30, curr_x - 0.08), curr_y - 0.15, tz + 0.13),
        (base_x + 0.35, -0.18, tz + 0.14),
        (base_x + 0.35, 0.18, tz + 0.14),
    ]
    for px, py, pz in park_poses:
        if try_move(robot, ctx, [px, py, pz], hook_yaw, allow_interp=True):
            lift_z = pz
            res = robot.find_color('blue')
            if res is not None:
                return res, lift_z

    return None, lift_z


def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or len(pts) == 0:
        ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
    else:
        z_top = float(np.percentile(pts[:, 2], 98))
        top = pts[pts[:, 2] >= z_top - 0.008]
        if len(top) < 20:
            top = pts[pts[:, 2] >= z_top - 0.015]
        if len(top) < 10:
            top = pts

        x_min = float(np.percentile(top[:, 0], 0.5))
        x_max = float(np.percentile(top[:, 0], 99.5))
        tool_x = 0.5 * (x_min + (x_max - 0.2))

        handle = top[top[:, 0] < tool_x + 0.14]
        if len(handle) >= 10:
            hy_min = float(np.percentile(handle[:, 1], 1.0))
            hy_max = float(np.percentile(handle[:, 1], 99.0))
            tool_y = 0.5 * (hy_min + hy_max)
        else:
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

        tool_z = float(np.median(top[:, 2]) - 0.025)
        ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
        ctx['tool_yaw'] = 0.0

    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        ctx['cube_xyz'] = None
        ctx['cube_yaw'] = 0.0


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])

    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is not None:
        cube_dist = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y)
    else:
        cube_dist = 0.80

    if cube_dist > 0.72:
        dx_choices = (0.020, 0.025, 0.030, 0.040)
    else:
        dx_choices = (0.030, 0.025, 0.020, 0.040)

    grasp_dx = dx_choices[0]
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10

    robot.open()
    for dx in dx_choices:
        cand_x = tx + dx
        if try_move(robot, ctx, [cand_x, grasp_y, lift_z], 0.0, allow_interp=True):
            if try_move(robot, ctx, [cand_x, grasp_y, grasp_z], 0.0, allow_interp=False):
                grasp_dx = dx
                break
            try_move(robot, ctx, [cand_x, grasp_y, lift_z], 0.0, allow_interp=False)
    robot.close()
    for lz in (tz + 0.10, tz + 0.08, tz + 0.06):
        if try_move(robot, ctx, [tx + grasp_dx, grasp_y, lz], 0.0, allow_interp=False):
            lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is None:
        res = robot.find_color('blue')
        if res is None:
            ctx['hook_ok'] = False
            return
        cube_xyz = np.array(res[0], dtype=float)
        ctx['cube_xyz'] = cube_xyz
        ctx['cube_yaw'] = float(res[1])

    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    l_in = float(ctx['hook_dx_inner'])
    lift_z = float(ctx['lift_z'])
    down_z = float(ctx['down_z'])
    tz = float(ctx['tool_xyz'][2])

    placed = reach_hook_pose(robot, ctx, cx, cy, cube_yaw, l_in, tz, lift_z, down_z)
    if placed is not None:
        hx, hy, yaw, eff_dy, lz, dz = placed
        ctx['hook_x'] = hx
        ctx['hook_y'] = hy
        ctx['hook_yaw'] = yaw
        ctx['hook_dy'] = eff_dy
        ctx['lift_z'] = lz
        ctx['down_z'] = dz
        ctx['hook_ok'] = True
    else:
        ctx['hook_ok'] = False


def pull(robot, ctx):
    if not ctx.get('hook_ok', False):
        return

    base_x = -0.615
    base_y = 0.0
    l_in = float(ctx['hook_dx_inner'])
    tz = float(ctx['tool_xyz'][2])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    hook_yaw = float(ctx['hook_yaw'])
    hook_dy = float(ctx['hook_dy'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])

    for attempt in range(4):
        dir_x, dir_y, max_pull = compute_pull_direction_and_dist(
            hook_x, hook_y, hook_yaw, hook_dy, l_in, base_x, base_y, attempt
        )

        steps = max(1, int(math.ceil(max_pull / 0.05)))
        curr_x = hook_x
        curr_y = hook_y

        for i in range(1, steps + 1):
            s = max_pull * (i / float(steps))
            nx = hook_x + dir_x * s
            ny = hook_y + dir_y * s
            if math.hypot(nx - base_x, ny - base_y) < 0.23:
                break
            if try_move(robot, ctx, [nx, ny, down_z], hook_yaw, allow_interp=False):
                curr_x = nx
                curr_y = ny
            else:
                mx = 0.5 * (curr_x + nx)
                my = 0.5 * (curr_y + ny)
                if math.hypot(mx - curr_x, my - curr_y) > 0.01 and try_move(
                    robot, ctx, [mx, my, down_z], hook_yaw, allow_interp=False
                ):
                    curr_x = mx
                    curr_y = my
                break

        res, lift_z = clear_and_find_cube(robot, ctx, curr_x, curr_y, hook_yaw, tz, lift_z, base_x)
        if res is None:
            break
        ncx, ncy = float(res[0][0]), float(res[0][1])
        ncube_yaw = float(res[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.52 or attempt == 3:
            break

        placed = reach_hook_pose(robot, ctx, ncx, ncy, ncube_yaw, l_in, tz, lift_z, tz + 0.008)
        if placed is None:
            break
        hook_x, hook_y, hook_yaw, hook_dy, lift_z, down_z = placed