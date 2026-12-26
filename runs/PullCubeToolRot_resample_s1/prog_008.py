def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def make_model_uv(step=0.012):
    pts = []
    nu1 = int(round(0.20 / step)) + 1
    nv1 = int(round(0.05 / step)) + 1
    for u in np.linspace(0.0, 0.20, nu1):
        for v in np.linspace(-0.025, 0.025, nv1):
            pts.append((u, v))
    nu2 = int(round(0.05 / step)) + 1
    nv2 = int(round(0.075 / step)) + 1
    for u in np.linspace(0.15, 0.20, nu2):
        for v in np.linspace(0.025 + step * 0.5, 0.10, nv2):
            pts.append((u, v))
    return np.asarray(pts, dtype=float)


def data_to_lshape_dist(u, v):
    dx1 = np.maximum(np.maximum(0.0 - u, u - 0.20), 0.0)
    dy1 = np.maximum(np.maximum(-0.025 - v, v - 0.025), 0.0)
    d1_sq = dx1 * dx1 + dy1 * dy1

    dx2 = np.maximum(np.maximum(0.15 - u, u - 0.20), 0.0)
    dy2 = np.maximum(np.maximum(0.0 - v, v - 0.10), 0.0)
    d2_sq = dx2 * dx2 + dy2 * dy2

    return np.sqrt(np.minimum(d1_sq, d2_sq))


def pose_loss(pxy, model_uv, ox, oy, theta, use_model=True):
    c = math.cos(theta)
    s = math.sin(theta)
    dx = pxy[:, 0] - ox
    dy = pxy[:, 1] - oy
    u = dx * c + dy * s
    v = -dx * s + dy * c

    d_data = data_to_lshape_dist(u, v)
    loss = float(np.mean(np.minimum(d_data, 0.04)))

    if use_model:
        du = model_uv[:, 0:1] - u[None, :]
        dv = model_uv[:, 1:2] - v[None, :]
        d_model = np.sqrt(np.min(du * du + dv * dv, axis=1))
        loss += 0.6 * float(np.mean(np.minimum(d_model, 0.04)))

    return loss


def downsample_xy(pts_xy, cell=0.006, max_pts=280):
    ij = np.floor(pts_xy / cell).astype(np.int64)
    min_i = int(np.min(ij[:, 0]))
    min_j = int(np.min(ij[:, 1]))
    span_j = int(np.max(ij[:, 1])) - min_j + 1
    keys = (ij[:, 0] - min_i) * span_j + (ij[:, 1] - min_j)
    uniq_keys, idx = np.unique(keys, return_index=True)
    if len(uniq_keys) > max_pts:
        pick = np.linspace(0, len(idx) - 1, max_pts).astype(int)
        idx = idx[pick]
    return pts_xy[idx]


def fit_tool_pose(pts_raw):
    pts = np.asarray(pts_raw, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]

    if len(pts) > 20:
        above = pts[pts[:, 2] > 0.003]
        if len(above) >= 20:
            pts = above

    pts_xy = pts[:, :2]
    if len(pts_xy) > 20:
        med = np.median(pts_xy, axis=0)
        dists = np.linalg.norm(pts_xy - med, axis=1)
        keep = pts_xy[dists < 0.25]
        if len(keep) >= 20:
            pts_xy = keep

    top_z = float(np.percentile(pts[:, 2], 95))
    if abs(top_z - 0.05) < 0.015:
        tool_z = 0.025
    else:
        tool_z = max(0.025, top_z - 0.025)

    pxy = downsample_xy(pts_xy, cell=0.006, max_pts=260)
    model_uv = make_model_uv(step=0.012)

    candidates = []
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    for theta in angles:
        c = math.cos(theta)
        s = math.sin(theta)
        u = pxy[:, 0] * c + pxy[:, 1] * s
        v = -pxy[:, 0] * s + pxy[:, 1] * c

        u_lo, u_hi = np.percentile(u, [1.0, 99.0])
        v_lo, v_hi = np.percentile(v, [1.0, 99.0])
        u0 = 0.5 * (u_lo + u_hi) - 0.10
        v0 = 0.5 * (v_lo + v_hi) - 0.0375

        ox = u0 * c - v0 * s
        oy = u0 * s + v0 * c
        score = pose_loss(pxy, model_uv, ox, oy, theta, use_model=False)
        candidates.append((score, ox, oy, float(theta)))

    candidates.sort(key=lambda item: item[0])

    best_loss = 1e9
    best_pose = (0.0, 0.0, 0.0)
    top_k = min(8, len(candidates))
    for i in range(top_k):
        cand_score, ox, oy, theta = candidates[i]
        loss = pose_loss(pxy, model_uv, ox, oy, theta, use_model=True)
        if loss < best_loss:
            best_loss = loss
            best_pose = (ox, oy, theta)

    ox, oy, theta = best_pose
    scales = [
        (0.008, 0.04),
        (0.003, 0.015),
        (0.0012, 0.006),
        (0.0005, 0.0025),
        (0.0002, 0.001),
    ]
    for ds, dt in scales:
        for it in range(18):
            improved = False
            c = math.cos(theta)
            s = math.sin(theta)
            moves = [
                (ds * c, ds * s, 0.0),
                (-ds * c, -ds * s, 0.0),
                (-ds * s, ds * c, 0.0),
                (ds * s, -ds * c, 0.0),
                (0.0, 0.0, dt),
                (0.0, 0.0, -dt),
            ]
            for dox, doy, dth in moves:
                nox = ox + dox
                noy = oy + doy
                nth = wrap_angle(theta + dth)
                loss = pose_loss(pxy, model_uv, nox, noy, nth, use_model=True)
                if loss < best_loss - 1e-7:
                    best_loss = loss
                    ox, oy, theta = nox, noy, nth
                    improved = True
            if not improved:
                break

    return np.array([ox, oy, tool_z], dtype=float), wrap_angle(theta)


def tool_to_world_xy(tool_xy, tool_yaw, u, v):
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    return np.array([
        tool_xy[0] + u * c - v * s,
        tool_xy[1] + u * s + v * c,
    ], dtype=float)


def compute_hook_tcp_xy(cube_xy, hook_yaw, u_grasp, v_grasp, u_clear, v_cube):
    ex = np.array([math.cos(hook_yaw), math.sin(hook_yaw)], dtype=float)
    ey = np.array([-math.sin(hook_yaw), math.cos(hook_yaw)], dtype=float)
    u_cube = 0.15 - u_clear
    return cube_xy + (u_grasp - u_cube) * ex + (v_grasp - v_cube) * ey


def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is not None and len(pts) >= 15:
        tool_xyz, tool_yaw = fit_tool_pose(pts)
    else:
        found = robot.find_color('red')
        if found is None:
            tool_xyz = np.array([0.0, 0.0, 0.025], dtype=float)
            tool_yaw = 0.0
        else:
            tool_xyz = np.asarray(found[0], dtype=float)
            tool_yaw = wrap_angle(float(found[1]))

    cube_found = robot.find_color('blue')
    if cube_found is None:
        cube_xyz = np.array([0.2, 0.0, 0.02], dtype=float)
    else:
        cube_xyz = np.asarray(cube_found[0], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw)
    ctx['cube_xyz'] = cube_xyz
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tool_yaw = wrap_angle(float(ctx['tool_yaw']))
    z_grasp = float(tool_xyz[2])
    z_hover = 0.16

    robot.open()

    for u_grasp in [0.03, 0.04, 0.05, 0.06]:
        gxy = tool_to_world_xy(tool_xyz[:2], tool_yaw, u_grasp, 0.0)
        ok_hover = robot.move([float(gxy[0]), float(gxy[1]), z_hover], tool_yaw)
        if not ok_hover:
            continue
        ok_down = robot.move([float(gxy[0]), float(gxy[1]), z_grasp], tool_yaw)
        if not ok_down:
            robot.move([float(gxy[0]), float(gxy[1]), z_hover], tool_yaw)
            continue
        robot.close()
        robot.move([float(gxy[0]), float(gxy[1]), z_hover], tool_yaw)
        ctx['grasp_u'] = u_grasp
        ctx['grasp_v'] = 0.0
        ctx['grasp_yaw'] = tool_yaw
        ctx['grasp_z'] = z_grasp
        return

    gxy = tool_to_world_xy(tool_xyz[:2], tool_yaw, 0.03, 0.0)
    robot.move([float(gxy[0]), float(gxy[1]), z_grasp], tool_yaw)
    robot.close()
    robot.move([float(gxy[0]), float(gxy[1]), z_hover], tool_yaw)
    ctx['grasp_u'] = 0.03
    ctx['grasp_v'] = 0.0
    ctx['grasp_yaw'] = tool_yaw
    ctx['grasp_z'] = z_grasp


def move_to_hook_pose(robot, cube_xy, base_xy, u_g, v_g, z_grasp):
    vec = cube_xy - base_xy
    radial_yaw = math.atan2(float(vec[1]), float(vec[0]))
    z_hover = 0.16
    z_mid = 0.08
    z_hook = max(0.028, z_grasp + 0.003)

    plans = [
        (radial_yaw, 0.048, 0.060, z_hook),
        (radial_yaw, 0.040, 0.060, z_hook),
        (radial_yaw, 0.034, 0.060, z_hook),
        (0.0, 0.045, 0.060, z_hook),
        (radial_yaw, 0.040, 0.056, z_hook + 0.004),
    ]

    for hook_yaw, u_clear, v_cube, zh in plans:
        tcp_xy = compute_hook_tcp_xy(cube_xy, hook_yaw, u_g, v_g, u_clear, v_cube)
        if not robot.move([float(tcp_xy[0]), float(tcp_xy[1]), z_hover], hook_yaw):
            continue
        robot.move([float(tcp_xy[0]), float(tcp_xy[1]), z_mid], hook_yaw)
        if robot.move([float(tcp_xy[0]), float(tcp_xy[1]), zh], hook_yaw):
            return hook_yaw, u_clear, v_cube, tcp_xy, zh
        robot.move([float(tcp_xy[0]), float(tcp_xy[1]), z_hover], hook_yaw)

    tcp_xy = compute_hook_tcp_xy(cube_xy, radial_yaw, u_g, v_g, 0.040, 0.060)
    return radial_yaw, 0.040, 0.060, tcp_xy, z_hook


def hook(robot, ctx):
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    base_xy = np.asarray(ctx.get('base_xy', [-0.615, 0.0]), dtype=float)
    u_g = float(ctx.get('grasp_u', 0.03))
    v_g = float(ctx.get('grasp_v', 0.0))
    z_grasp = float(ctx.get('grasp_z', 0.025))

    hook_yaw, u_clear, v_cube, tcp_xy, z_hook = move_to_hook_pose(
        robot, cube_xy, base_xy, u_g, v_g, z_grasp
    )
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_u_clear'] = u_clear
    ctx['hook_v_cube'] = v_cube
    ctx['hook_tcp_xy'] = tcp_xy
    ctx['hook_z'] = z_hook


def execute_pull(robot, cube_xy, base_xy, hook_yaw, u_clear, tcp_xy, z_hook, u_g):
    ex = np.array([math.cos(hook_yaw), math.sin(hook_yaw)], dtype=float)
    d_cube = float(np.dot(cube_xy - base_xy, ex))
    target_dist = 0.42
    max_tcp_pull = max(0.0, float(np.dot(tcp_xy - base_xy, ex)) - 0.28)
    desired_pull = max(0.0, (d_cube - target_dist) + u_clear)
    total_pull = min(desired_pull, max_tcp_pull)

    step = 0.03
    n_steps = max(1, int(math.ceil(total_pull / step)))
    for i in range(1, n_steps + 1):
        s = total_pull * (float(i) / float(n_steps))
        p_xy = tcp_xy - s * ex
        ok = robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], hook_yaw)
        if not ok:
            break

    last_s = total_pull * (float(i) / float(n_steps))
    end_xy = tcp_xy - last_s * ex
    robot.move([float(end_xy[0]), float(end_xy[1]), 0.16], hook_yaw)


def pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', [-0.615, 0.0]), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    hook_yaw = float(ctx['hook_yaw'])
    u_clear = float(ctx['hook_u_clear'])
    tcp_xy = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    z_hook = float(ctx['hook_z'])
    u_g = float(ctx.get('grasp_u', 0.03))
    v_g = float(ctx.get('grasp_v', 0.0))
    z_grasp = float(ctx.get('grasp_z', 0.025))

    execute_pull(robot, cube_xy, base_xy, hook_yaw, u_clear, tcp_xy, z_hook, u_g)

    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.asarray(check[0], dtype=float)
        ctx['cube_xyz'] = new_cube
        dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if dist >= 0.52:
            hook_yaw2, u_clear2, v_cube2, tcp_xy2, z_hook2 = move_to_hook_pose(
                robot, new_cube[:2], base_xy, u_g, v_g, z_grasp
            )
            execute_pull(robot, new_cube[:2], base_xy, hook_yaw2, u_clear2, tcp_xy2, z_hook2, u_g)
            check2 = robot.find_color('blue')
            if check2 is not None:
                ctx['cube_xyz'] = np.asarray(check2[0], dtype=float)