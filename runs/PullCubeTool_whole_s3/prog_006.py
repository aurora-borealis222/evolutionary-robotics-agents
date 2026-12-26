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
    for lz in (lift_z, tz + 0.075, tz + 0.060, tz + 0.050):
        if all(abs(lz - prev) > 0.008 for prev in lz_list):
            lz_list.append(lz)

    dz_list = [down_z, tz + 0.014, tz + 0.020]

    candidates = []
    for margin in (0.022, 0.014, 0.006):
        hx, hy = tcp_for_hook(cx, cy, l_in, 0.058, margin, 0.0, cube_yaw)
        candidates.append((0, math.hypot(hx - base_x, hy - base_y), hx, hy, 0.0, 0.058))

    alt_candidates = []
    for hook_dy in (0.062, 0.070):
        for margin in (0.020, 0.012, 0.005):
            r_est = l_in - (0.024 + margin)
            alpha = math.atan2(hook_dy, max(r_est, 0.01))
            yaw_opt = max(-0.85, min(0.85, phi - alpha))
            for frac in (1.0, 0.6, 0.3):
                yaw = yaw_opt * frac
                half_ext = cube_half_extent(yaw, cube_yaw)
                eff_dy = max(hook_dy, 0.025 + half_ext + 0.004)
                eff_dy = min(eff_dy, 0.102 - half_ext)
                if eff_dy < 0.025 + half_ext:
                    continue
                hx, hy = tcp_for_hook(cx, cy, l_in, eff_dy, margin, yaw, cube_yaw)
                alt_candidates.append(
                    (1, math.hypot(hx - base_x, hy - base_y), hx, hy, yaw, eff_dy)
                )

    alt_candidates.sort(key=lambda item: item[1])
    ordered = candidates[:1] + alt_candidates[:12] + candidates[1:]

    seen = []
    filtered = []
    for item in ordered:
        hx, hy, yaw = item[2], item[3], item[4]
        dup = False
        for sx, sy, syaw in seen:
            if abs(hx - sx) < 0.006 and abs(hy - sy) < 0.006 and abs(yaw - syaw) < 0.04:
                dup = True
                break
        if not dup:
            seen.append((hx, hy, yaw))
            filtered.append(item)

    for idx, item in enumerate(filtered):
        hx, hy, yaw, eff_dy = item[2], item[3], item[4], item[5]
        use_interp = idx < 6
        for lz in lz_list:
            if try_move(robot, ctx, [hx, hy, lz], yaw, allow_interp=use_interp):
                for dz in dz_list:
                    if try_move(robot, ctx, [hx, hy, dz], yaw, allow_interp=False):
                        return (hx, hy, yaw, eff_dy, lz, dz)
                try_move(robot, ctx, [hx, hy, lz], yaw, allow_interp=False)
                break
    return None


def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or len(pts) == 0:
        ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
    else:
        z_top = float(np.percentile(pts[:, 2], 98))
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
        if try_move(robot, ctx, [cand_x, grasp_y, lift_z], 0.0, allow_interp=False):
            if try_move(robot, ctx, [cand_x, grasp_y, grasp_z], 0.0, allow_interp=False):
                grasp_dx = dx
                break
            try_move(robot, ctx, [cand_x, grasp_y, lift_z], 0.0, allow_interp=False)
    robot.close()
    try_move(robot, ctx, [tx + grasp_dx, grasp_y, lift_z], 0.0, allow_interp=False)

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.058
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

    for attempt in range(3):
        if hook_yaw >= 0.0:
            dir_x = -1.0
            dir_y = 0.0
            cube_est_x = hook_x + l_in * math.cos(hook_yaw) - hook_dy * math.sin(hook_yaw)
            cube_est_y = hook_y + l_in * math.sin(hook_yaw) + hook_dy * math.cos(hook_yaw)
            desired_dist = 0.44
            dy_base = abs(cube_est_y - base_y)
            if dy_base < desired_dist:
                target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
            else:
                target_cx = base_x + 0.18
            target_cx = max(target_cx, base_x + 0.25)
            pull_dist = max(0.0, cube_est_x - target_cx)
        else:
            dir_x = -math.cos(hook_yaw)
            dir_y = -math.sin(hook_yaw)
            cube_est_y = hook_y + l_in * math.sin(hook_yaw) + hook_dy * math.cos(hook_yaw)
            if cube_est_y > 0.0 and attempt < 2:
                pull_dist = 0.24
            else:
                pull_dist = 0.46

        max_pull = pull_dist
        steps = max(1, int(math.ceil(max_pull / 0.05)))
        curr_x = hook_x
        curr_y = hook_y

        for i in range(1, steps + 1):
            s = max_pull * (i / float(steps))
            nx = hook_x + dir_x * s
            ny = hook_y + dir_y * s
            if math.hypot(nx - base_x, ny - base_y) < 0.24:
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

        clear_z = max(lift_z, tz + 0.085)
        if not try_move(robot, ctx, [curr_x, curr_y, clear_z], hook_yaw, allow_interp=False):
            try_move(robot, ctx, [curr_x, curr_y, lift_z], hook_yaw, allow_interp=False)
        else:
            lift_z = clear_z

        retreat_x = curr_x - 0.05
        retreat_y = curr_y - 0.06 if curr_y > -0.20 else curr_y
        if not try_move(robot, ctx, [retreat_x, retreat_y, lift_z], hook_yaw, allow_interp=False):
            try_move(robot, ctx, [curr_x, curr_y, tz + 0.12], hook_yaw, allow_interp=False)

        res = robot.find_color('blue')
        if res is None:
            break
        ncx, ncy = float(res[0][0]), float(res[0][1])
        ncube_yaw = float(res[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.52 or attempt == 2:
            break

        placed = reach_hook_pose(robot, ctx, ncx, ncy, ncube_yaw, l_in, tz, lift_z, tz + 0.008)
        if placed is None:
            break
        hook_x, hook_y, hook_yaw, hook_dy, lift_z, down_z = placed