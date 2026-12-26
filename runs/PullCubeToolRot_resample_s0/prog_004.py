def cad_perimeter_points(spacing=0.015):
    verts = [
        (0.0, -0.025),
        (0.20, -0.025),
        (0.20, 0.10),
        (0.15, 0.10),
        (0.15, 0.025),
        (0.0, 0.025),
    ]
    pts = []
    num_v = len(verts)
    for idx in range(num_v):
        p0 = verts[idx]
        p1 = verts[(idx + 1) % num_v]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        steps = max(2, int(round(length / spacing)))
        for k in range(steps):
            t = k / float(steps)
            pts.append((p0[0] + t * dx, p0[1] + t * dy))
    return np.asarray(pts, dtype=float)


def obs_to_cad_dist(lx, ly):
    dx1 = np.maximum(np.maximum(0.0 - lx, 0.0), lx - 0.20)
    dy1 = np.maximum(np.maximum(-0.025 - ly, 0.0), ly - 0.025)
    d1 = np.hypot(dx1, dy1)
    dx2 = np.maximum(np.maximum(0.15 - lx, 0.0), lx - 0.20)
    dy2 = np.maximum(np.maximum(0.0 - ly, 0.0), ly - 0.10)
    d2 = np.hypot(dx2, dy2)
    return np.minimum(d1, d2)


def fit_loss(obs_xy, cad_pts, tx, ty, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    rx = obs_xy[:, 0] - tx
    ry = obs_xy[:, 1] - ty
    lx = rx * c + ry * s
    ly = -rx * s + ry * c
    d_obs = obs_to_cad_dist(lx, ly)
    l_obs = float(np.mean(np.minimum(d_obs, 0.03) ** 2))

    wx = tx + cad_pts[:, 0] * c - cad_pts[:, 1] * s
    wy = ty + cad_pts[:, 0] * s + cad_pts[:, 1] * c
    dx = wx[:, None] - obs_xy[None, :, 0]
    dy = wy[:, None] - obs_xy[None, :, 1]
    d_cad = np.sqrt(np.min(dx * dx + dy * dy, axis=1))
    l_cad = float(np.mean(np.minimum(d_cad, 0.03) ** 2))
    return l_obs + 0.5 * l_cad


def subsample_points(arr, max_n):
    n = len(arr)
    if n <= max_n:
        return arr
    indices = np.linspace(0, n - 1, max_n).astype(int)
    return arr[indices]


def fit_tool_pose_2d(raw_pts):
    pts = np.asarray(raw_pts, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]

    z_filt = pts[(pts[:, 2] > 0.005) & (pts[:, 2] < 0.12)]
    if len(z_filt) >= 20:
        pts = z_filt

    med_xy = np.median(pts[:, :2], axis=0)
    dists = np.hypot(pts[:, 0] - med_xy[0], pts[:, 1] - med_xy[1])
    pts_clean = pts[dists < 0.28]
    if len(pts_clean) >= 20:
        pts = pts_clean

    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts) >= 40:
        xy_all = top_pts[:, :2]
    else:
        xy_all = pts[:, :2]

    xy_coarse = subsample_points(xy_all, 220)
    xy_fine = subsample_points(xy_all, 600)
    cad_pts = cad_perimeter_points(0.015)

    best_loss = float('inf')
    best_yaw = 0.0
    best_tx = 0.0
    best_ty = 0.0

    yaws = np.linspace(-math.radians(70.0), math.radians(70.0), 71)
    for yaw in yaws:
        yaw_f = float(yaw)
        c = math.cos(yaw_f)
        s = math.sin(yaw_f)
        u = xy_coarse[:, 0] * c + xy_coarse[:, 1] * s
        v = -xy_coarse[:, 0] * s + xy_coarse[:, 1] * c

        u_min, u_max = float(np.min(u)), float(np.max(u))
        v_min, v_max = float(np.min(v)), float(np.max(v))
        u_p2, u_p98 = float(np.percentile(u, 2)), float(np.percentile(u, 98))
        v_p2, v_p98 = float(np.percentile(v, 2)), float(np.percentile(v, 98))

        candidates = [
            (0.5 * (u_min + u_max) - 0.10, 0.5 * (v_min + v_max) - 0.0375),
            (0.5 * (u_p2 + u_p98) - 0.10, 0.5 * (v_p2 + v_p98) - 0.0375),
        ]
        for u0, v0 in candidates:
            tx = u0 * c - v0 * s
            ty = u0 * s + v0 * c
            loss = fit_loss(xy_coarse, cad_pts, tx, ty, yaw_f)
            if loss < best_loss:
                best_loss = loss
                best_yaw = yaw_f
                best_tx = tx
                best_ty = ty

    best_loss = fit_loss(xy_fine, cad_pts, best_tx, best_ty, best_yaw)
    pivot_lx = 0.11
    pivot_ly = 0.015
    scales = [
        (math.radians(2.0), 0.015),
        (math.radians(1.0), 0.008),
        (math.radians(0.5), 0.004),
        (math.radians(0.2), 0.002),
        (math.radians(0.1), 0.001),
    ]
    for d_yaw, d_t in scales:
        for round_idx in range(8):
            improved = False
            pc_x = best_tx + pivot_lx * math.cos(best_yaw) - pivot_ly * math.sin(best_yaw)
            pc_y = best_ty + pivot_lx * math.sin(best_yaw) + pivot_ly * math.cos(best_yaw)
            for sign in (-1.0, 1.0):
                cyaw = best_yaw + sign * d_yaw
                ctx_v = pc_x - (pivot_lx * math.cos(cyaw) - pivot_ly * math.sin(cyaw))
                cty_v = pc_y - (pivot_lx * math.sin(cyaw) + pivot_ly * math.cos(cyaw))
                loss = fit_loss(xy_fine, cad_pts, ctx_v, cty_v, cyaw)
                if loss < best_loss - 1e-12:
                    best_loss = loss
                    best_yaw = cyaw
                    best_tx = ctx_v
                    best_ty = cty_v
                    improved = True

            for ox in (-d_t, 0.0, d_t):
                for oy in (-d_t, 0.0, d_t):
                    if ox == 0.0 and oy == 0.0:
                        continue
                    ctx_v = best_tx + ox
                    cty_v = best_ty + oy
                    loss = fit_loss(xy_fine, cad_pts, ctx_v, cty_v, best_yaw)
                    if loss < best_loss - 1e-12:
                        best_loss = loss
                        best_tx = ctx_v
                        best_ty = cty_v
                        improved = True

            if not improved:
                break

    return np.array([best_tx, best_ty, 0.025], dtype=float), float(best_yaw)


def tcp_for_tool_point(world_xy, tool_lx, tool_ly, yaw, grasp_lx):
    dx = tool_lx - grasp_lx
    dy = tool_ly
    c = math.cos(yaw)
    s = math.sin(yaw)
    tcp_x = float(world_xy[0]) - (dx * c - dy * s)
    tcp_y = float(world_xy[1]) - (dx * s + dy * c)
    return tcp_x, tcp_y


def perceive(robot, ctx):
    blue_res = robot.find_color('blue')
    if blue_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(blue_res[0], dtype=float)
    ctx['cube_xyz'] = cube_xyz

    red_pts = robot.color_points('red')
    if red_pts is not None and len(red_pts) >= 10:
        tool_xyz, tool_yaw = fit_tool_pose_2d(red_pts)
    else:
        red_res = robot.find_color('red')
        if red_res is None:
            raise RuntimeError('Red tool not found')
        tool_xyz = np.asarray(red_res[0], dtype=float)
        tool_xyz[2] = 0.025
        tool_yaw = float(red_res[1])

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = tool_yaw


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tool_yaw = float(ctx['tool_yaw'])

    grasp_lx = 0.04
    grasp_z = 0.025
    gx = tool_xyz[0] + grasp_lx * math.cos(tool_yaw)
    gy = tool_xyz[1] + grasp_lx * math.sin(tool_yaw)

    ctx['grasp_lx'] = grasp_lx
    ctx['grasp_z'] = grasp_z

    robot.open()
    approach_z = 0.14
    if not robot.move(np.array([gx, gy, approach_z], dtype=float), tool_yaw):
        robot.move(np.array([gx, gy, 0.11], dtype=float), tool_yaw)

    if not robot.move(np.array([gx, gy, grasp_z], dtype=float), tool_yaw):
        robot.move(np.array([gx, gy, 0.03], dtype=float), tool_yaw)

    robot.close()
    if not robot.move(np.array([gx, gy, approach_z], dtype=float), tool_yaw):
        robot.move(np.array([gx, gy, 0.11], dtype=float), tool_yaw)


def move_to_hook_pose(robot, cube_xy, grasp_lx, base_xy):
    vec = cube_xy - base_xy
    dist = float(math.hypot(vec[0], vec[1]))
    u_r = vec / max(dist, 1e-6)
    alpha = math.atan2(vec[1], vec[0])

    candidates = [
        (0.110, 0.0625, 0.0),
        (0.115, 0.0625, 0.0),
        (0.120, 0.0625, 0.0),
        (0.125, 0.0625, 0.0),
        (0.110, 0.0625, 0.08),
        (0.110, 0.0625, -0.08),
        (0.115, 0.0550, 0.0),
        (0.105, 0.0700, 0.0),
    ]
    high_zs = [0.12, 0.10, 0.15]
    pull_zs = [0.028, 0.032, 0.036]

    for lx_p, ly_p, yaw_off in candidates:
        hyaw = alpha + yaw_off
        tx, ty = tcp_for_tool_point(cube_xy, lx_p, ly_p, hyaw, grasp_lx)
        used_high = None
        for hz in high_zs:
            if robot.move(np.array([tx, ty, hz], dtype=float), hyaw):
                used_high = hz
                break
        if used_high is None:
            continue

        used_pull = None
        for pz in pull_zs:
            if robot.move(np.array([tx, ty, pz], dtype=float), hyaw):
                used_pull = pz
                break
        if used_pull is not None:
            return np.array([tx, ty, used_pull], dtype=float), hyaw, u_r, lx_p, ly_p

    raise RuntimeError('Could not reach hook pose')


def hook(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'], dtype=float)[:2]
    grasp_lx = float(ctx.get('grasp_lx', 0.04))

    hook_tcp, hook_yaw, u_r, lx_p, ly_p = move_to_hook_pose(robot, cube_xy, grasp_lx, base_xy)
    ctx['hook_tcp'] = hook_tcp
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_dir'] = u_r
    ctx['hook_lx'] = lx_p
    ctx['hook_ly'] = ly_p


def execute_pull_motion(robot, hook_tcp, hook_yaw, u_r, hook_lx, cube_xy, base_xy):
    cube_dist = float(math.hypot(cube_xy[0] - base_xy[0], cube_xy[1] - base_xy[1]))
    if cube_dist <= 0.55:
        return hook_tcp

    d_target = 0.42
    gap = max(0.0, (0.15 - 0.02) - hook_lx)
    pull_dist = max(0.0, cube_dist - d_target) + gap

    tcp_dist = float(math.hypot(hook_tcp[0] - base_xy[0], hook_tcp[1] - base_xy[1]))
    max_pull = max(0.0, tcp_dist - 0.25)
    pull_dist = min(pull_dist, max_pull)

    steps = max(1, int(math.ceil(pull_dist / 0.05)))
    last_tcp = np.array(hook_tcp, dtype=float)
    for step_idx in range(1, steps + 1):
        dist = pull_dist * (step_idx / float(steps))
        target = np.array([
            hook_tcp[0] - u_r[0] * dist,
            hook_tcp[1] - u_r[1] * dist,
            hook_tcp[2],
        ], dtype=float)
        if not robot.move(target, hook_yaw):
            break
        last_tcp = target
    return last_tcp


def pull(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'], dtype=float)[:2]
    hook_tcp = np.asarray(ctx['hook_tcp'], dtype=float)
    hook_yaw = float(ctx['hook_yaw'])
    u_r = np.asarray(ctx['hook_dir'], dtype=float)
    hook_lx = float(ctx.get('hook_lx', 0.11))
    grasp_lx = float(ctx.get('grasp_lx', 0.04))

    last_tcp = execute_pull_motion(robot, hook_tcp, hook_yaw, u_r, hook_lx, cube_xy, base_xy)

    blue_res = robot.find_color('blue')
    if blue_res is not None:
        new_cube = np.asarray(blue_res[0], dtype=float)
        ctx['cube_xyz'] = new_cube
        new_dist = float(math.hypot(new_cube[0] - base_xy[0], new_cube[1] - base_xy[1]))
        if new_dist >= 0.55:
            robot.move(np.array([last_tcp[0], last_tcp[1], 0.12], dtype=float), hook_yaw)
            retry_tcp, retry_yaw, retry_ur, retry_lx, retry_ly = move_to_hook_pose(
                robot, new_cube[:2], grasp_lx, base_xy
            )
            ctx['hook_tcp'] = retry_tcp
            ctx['hook_yaw'] = retry_yaw
            ctx['hook_dir'] = retry_ur
            ctx['hook_lx'] = retry_lx
            ctx['hook_ly'] = retry_ly
            last_tcp = execute_pull_motion(
                robot, retry_tcp, retry_yaw, retry_ur, retry_lx, new_cube[:2], base_xy
            )
            hook_yaw = retry_yaw

    robot.move(np.array([last_tcp[0], last_tcp[1], last_tcp[2] + 0.08], dtype=float), hook_yaw)